import os
import re
import sys
import time

from dotenv import load_dotenv
from google import genai
from google.genai import types
from pinecone import Pinecone, ServerlessSpec

from rag.config import (
    CHUNK_STRATEGY, CHUNK_WORDS, EMBED_BATCH, EMBED_DIM, EMBED_MODEL, INDEX_NAME,
    NAMESPACE, OVERLAP_WORDS, TXT_PATH, UPSERT_BATCH,
)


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


# "3.6.1 Length of Probation", "10.1Resignation" (missing space in the source text)
SUBSECTION_RE = re.compile(r"^(\d{1,2}(?:\.\d{1,2}){1,3})\.?\s*([A-Z].*)$")
# "2 DUTIES, RIGHTS AND OBLIGATIONS", "5. ATTENDANCE AND LEAVE"
CHAPTER_RE = re.compile(r"^(\d{1,2})\.?\s+([A-Z][A-Z ,&/'()-]{3,})$")
MAX_HEADING_CHARS = 90   # longer numbered lines are clauses inside a section, not headings
MIN_SECTION_WORDS = 20   # heading-only sections are merged into the next one


def find_heading(line, chapter):
    """Return (number, title) if the line is a section heading of the current chapter."""
    line = re.sub(r"^(\d) (\d) \.", r"\1\2.", line.strip())  # "1 1 . INFORMATION" -> "11."
    if not line or len(line) > MAX_HEADING_CHARS:
        return None
    match = CHAPTER_RE.match(line)
    if match:
        return match.group(1), match.group(2).strip()
    match = SUBSECTION_RE.match(line)
    if match and match.group(1).split(".")[0] == chapter:
        return match.group(1), match.group(2).strip()
    return None


def split_sections(pages):
    """Split the manual into sections using its numbered headings (2.1, 3.6.1, ...)."""
    sections = [{"section": "front matter", "title": "", "words": []}]
    chapter = None
    for page_no, text in pages:
        for line in text.splitlines():
            heading = find_heading(line, chapter)
            if heading:
                number, title = heading
                chapter = number.split(".")[0]
                sections.append({"section": number, "title": title, "words": []})
                continue
            sections[-1]["words"].extend((word, page_no) for word in line.split())
    return sections


def chunk_sections(pages):
    """One chunk per section; long sections are split into overlapping windows.
    Each chunk starts with its section number and title so it can be cited."""
    if CHUNK_WORDS <= 0 or OVERLAP_WORDS < 0 or OVERLAP_WORDS >= CHUNK_WORDS:
        raise ValueError("Chunk size must be positive and overlap smaller than chunk size")

    chunks, carry = [], ""
    for section in split_sections(pages):
        words = section["words"]
        header = f"Section {section['section']} {section['title']}".strip()
        if len(words) < MIN_SECTION_WORDS:
            if words:
                carry += f"{header}: {' '.join(w for w, _ in words)}\n"
            elif section["section"] != "front matter":
                carry += f"{header}\n"
            continue
        step = CHUNK_WORDS - OVERLAP_WORDS
        for start in range(0, len(words), step):
            window = words[start:start + CHUNK_WORDS]
            chunks.append({
                "text": f"{carry}{header}:\n" + " ".join(w for w, _ in window),
                "section": section["section"],
                "title": section["title"],
                "page_start": window[0][1],
                "page_end": window[-1][1],
            })
            carry = ""
            if start + CHUNK_WORDS >= len(words):
                break

    print(f"Created {len(chunks)} section chunks (max {CHUNK_WORDS} words, {OVERLAP_WORDS} overlap).")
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

    if CHUNK_STRATEGY not in {"words", "sections"}:
        raise ValueError("CHUNK_STRATEGY must be 'words' or 'sections'")
    pages = load_pages(TXT_PATH)
    chunks = chunk_sections(pages) if CHUNK_STRATEGY == "sections" else chunk_pages(pages)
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
                    **({"section": chunks[i]["section"], "title": chunks[i]["title"]}
                       if "section" in chunks[i] else {}),
                },
            }
            for i in range(start, min(start + UPSERT_BATCH, len(chunks)))
        ]
        index.upsert(vectors=batch, namespace=NAMESPACE)
        print(f"  upserted {len(batch)} vectors")


if __name__ == "__main__":
    main()
