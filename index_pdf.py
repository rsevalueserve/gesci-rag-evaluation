import os
import re
import sys
import time
import pinecone
import fitz  # PyMuPDF

from dotenv import load_dotenv
from google import genai
from google.genai import types
from pinecone import Pinecone, ServerlessSpec

# ---------------------------- Configuration ----------------------------
TXT_PATH = "Gesci_Project.txt"
INDEX_NAME = "gesci-rag"
NAMESPACE = "gesci-hr-manual"
CHUNK_WORDS = 1000          # words per chunk
OVERLAP_WORDS = 200         # words shared between consecutive chunks
EMBED_MODEL = "gemini-embedding-001"
EMBED_DIM = 768             # must match the Pinecone index dimension
EMBED_BATCH = 50            # chunks per embedding call
UPSERT_BATCH = 20           # vectors per Pinecone upsert
# -----------------------------------------------------------------------


def load_pages(path):
    """Read the text and split it on '--- Page N ---' markers."""
    with open(path, encoding="utf-8") as file:
        text = file.read()
    markers = list(re.finditer(r"(?m)^--- Page (\d+) ---[ \t\r]*$", text))
    if not markers:
        raise ValueError(f"No page markers found in {path!r}")

    return [
        (
            int(marker.group(1)),
            text[marker.end():markers[index + 1].start()].strip()
            if index + 1 < len(markers)
            else text[marker.end():].strip(),
        )
        for index, marker in enumerate(markers)
    ]


def chunk_pages(pages):
    """Create sliding-window word chunks and retain the page numbers they span."""
    if CHUNK_WORDS <= 0 or OVERLAP_WORDS < 0 or OVERLAP_WORDS >= CHUNK_WORDS:
        raise ValueError("Chunk size must be positive and overlap smaller than chunk size")

    words = []
    for page_no, text in pages:
        words.extend((word, page_no) for word in text.split())

    step = CHUNK_WORDS - OVERLAP_WORDS
    chunks = []
    for start in range(0, len(words), step):
        window = words[start:start + CHUNK_WORDS]
        chunks.append({
            "text": " ".join(word for word, _ in window),
            "page_start": window[0][1],
            "page_end": window[-1][1],
        })
        if start + CHUNK_WORDS >= len(words):
            break

    print(f"Created {len(chunks)} chunks ({CHUNK_WORDS} words, {OVERLAP_WORDS} overlap).")
    return chunks


def embed_texts(client, texts):
    vectors = []
    for i in range(0, len(texts), EMBED_BATCH):
        response = client.models.embed_content(
            model=EMBED_MODEL,
            contents=texts[i:i + EMBED_BATCH],
            config=types.EmbedContentConfig(
                task_type="RETRIEVAL_DOCUMENT",
                output_dimensionality=EMBED_DIM,
            ),
        )
        vectors.extend(embedding.values for embedding in response.embeddings)

    print(f"  embedded {len(vectors)}/{len(texts)}")
    return vectors


def get_or_create_index(pc):
    if not pc.has_index(INDEX_NAME):
        print(f"Creating Pinecone index '{INDEX_NAME}'...")
        pc.create_index(
            name=INDEX_NAME,
            dimension=EMBED_DIM,
            metric="cosine",
            spec=ServerlessSpec(cloud="aws", region="us-east-1"),
        )

    while not pc.describe_index(INDEX_NAME).status["ready"]:
        time.sleep(2)

    return pc.Index(INDEX_NAME)


def main():
    load_dotenv()
    google_key = os.getenv("GOOGLE_API_KEY")
    pinecone_key = os.getenv("PINECONE_API_KEY")
    if not google_key or not pinecone_key:
        missing_keys = [
            key for key, value in (
                ("GOOGLE_API_KEY", google_key),
                ("PINECONE_API_KEY", pinecone_key),
            )
            if not value
        ]
        print(f"Missing required environment variables: {', '.join(missing_keys)}", file=sys.stderr)
        raise SystemExit(1)
    if UPSERT_BATCH <= 0:
        raise ValueError("UPSERT_BATCH must be positive")

    client = genai.Client(api_key=google_key)
    pc = Pinecone(api_key=pinecone_key)
    index = get_or_create_index(pc)

    chunks = chunk_pages(load_pages(TXT_PATH))
    if not chunks:
        print("No text chunks to index.")
        return

    vectors = embed_texts(client, [chunk["text"] for chunk in chunks])
    if len(vectors) != len(chunks):
        raise RuntimeError(f"Expected {len(chunks)} embeddings, received {len(vectors)}")

    for start in range(0, len(chunks), UPSERT_BATCH):
        batch = [
            {
                "id": f"chunk-{i}",
                "values": vectors[i],
                "metadata": {
                    "text": chunks[i]["text"],
                    "page_start": chunks[i]["page_start"],
                    "page_end": chunks[i]["page_end"],
                },
            }
            for i in range(start, min(start + UPSERT_BATCH, len(chunks)))
        ]
        index.upsert(vectors=batch, namespace=NAMESPACE)
        print(f"  upserted {len(batch)} vectors")


if __name__ == "__main__":
    main()
