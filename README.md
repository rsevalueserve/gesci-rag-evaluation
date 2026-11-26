# Preguntas sobre el manual

Primero indexa `Gesci_Project.txt` con `uv run python index_pdf.py`. Configura
`GOOGLE_API_KEY` y `PINECONE_API_KEY` en el entorno o en `.env`.

Para consultar el manual:

```bash
uv run python ask_question.py "What is the leave policy?"
```

Sin argumentos, el programa acepta varias preguntas; escribe `exit` o `quit`
para terminar. El modelo de generación se configura en `LLM_MODEL` de
`ask_question.py` y debe estar disponible para tu cuenta de Gemini.

Las preguntas y los fragmentos recuperados se envían a Google; las consultas
de vectores se envían a Pinecone. Comprueba que tienes autorización para
procesar estos datos y considera los costos de ambos servicios.