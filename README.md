# Cricket Rules RAG

## Setup

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
Copy-Item .env.example .env
```

Place the ICC Men's Test, ODI, and T20I Playing Conditions PDFs in `data/`.
Then ingest them into the persistent Chroma collection:

```powershell
python -m app.ingest
```

The ingestion script stores overlapping chunks without crossing detected
clause boundaries, prefixes child clauses with their parent headings, and
keeps chunks within the embedding model's sequence length including that
context. It removes cover, contents, and running header/footer noise while
retaining substantive unnumbered material such as appendices. It records the
source filename, 1-based PDF page, clause number, and match format.
Re-ingestion removes stale chunks from the collection.
Chunk size, overlap, embedding model, and Chroma settings can be configured
in `.env`.

Run the chunking tests with:

```powershell
pytest
```