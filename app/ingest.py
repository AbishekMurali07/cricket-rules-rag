"""Ingest cricket playing-conditions PDFs into a persistent Chroma collection."""

from __future__ import annotations

import hashlib
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable

from pypdf import PdfReader


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIRECTORY = PROJECT_ROOT / "data"
CLAUSE_PATTERN = re.compile(
    r"^\s*((?:\d{1,2}\.)+\d{1,2}|(?:\d{1,2}\.))\s+(.*)$"
)
NUMBERED_HEADING_PATTERN = re.compile(
    r"^\s*\d{1,2}\s+[A-Z][A-Z0-9\s&/;,'():-]{2,}$"
)
APPENDIX_HEADING_PATTERN = re.compile(r"^\s*APPENDIX\s+[A-Z]\b", re.IGNORECASE)
TOC_DOTS_PATTERN = re.compile(r"\.{3,}")
PAGE_NUMBER_PATTERN = re.compile(r"\d{1,3}")
RUNNING_MATTER_PATTERN = re.compile(
    r"^(?:ICC\s+MEN.*|PLAYING CONDITIONS|EFFECTIVE FROM\b.*)$",
    re.IGNORECASE,
)
WORD_PATTERN = re.compile(r"\S+")


@dataclass(frozen=True)
class Chunk:
    text: str
    page: int
    clause_number: str
    match_format: str


@dataclass
class _PageUnit:
    kind: str
    lines: list[str]
    clause_number: str = "Unknown"


@dataclass
class _HeadingContext:
    section_headings: list[str]
    clause_headings: dict[str, str]
    last_was_section: bool = False


def match_format_for(filename: str) -> str:
    """Return the match format encoded in an ICC PDF's filename."""
    normalized = Path(filename).stem.lower()
    for match_format in ("t20i", "odi", "test"):
        if re.search(rf"(?:^|[-_ ]){match_format}(?:$|[-_ ])", normalized):
            return match_format.upper()
    raise ValueError(f"Cannot determine match format from PDF filename: {filename}")


def _clean_page_text(text: str) -> str:
    lines = [line.replace("\xa0", " ").strip() for line in text.splitlines()]
    if sum(bool(TOC_DOTS_PATTERN.search(line)) for line in lines) >= 3:
        return ""
    cleaned = [
        line
        for line in lines
        if line
        and not TOC_DOTS_PATTERN.search(line)
        and not PAGE_NUMBER_PATTERN.fullmatch(line)
        and not RUNNING_MATTER_PATTERN.fullmatch(line)
    ]
    return "\n".join(cleaned)


def _is_section_heading(line: str) -> bool:
    if NUMBERED_HEADING_PATTERN.fullmatch(line) or APPENDIX_HEADING_PATTERN.match(line):
        return True
    return (
        len(line) <= 100
        and line == line.upper()
        and any(character.isalpha() for character in line)
        and len(line.split()) <= 12
        and not re.search(r"[.!?;:]$", line)
    )


def _page_units(text: str) -> list[_PageUnit]:
    units: list[_PageUnit] = []
    current: _PageUnit | None = None
    for line in text.splitlines():
        clause_match = CLAUSE_PATTERN.match(line)
        if clause_match and re.fullmatch(r"\(.*\)\.?", clause_match.group(2).strip()):
            if current is None:
                current = _PageUnit(kind="unknown", lines=[line])
            else:
                current.lines.append(line)
            continue
        if clause_match:
            if current is not None:
                units.append(current)
            current = _PageUnit(
                kind="clause",
                lines=[line],
                clause_number=clause_match.group(1).rstrip("."),
            )
        elif _is_section_heading(line):
            if current is not None:
                units.append(current)
            current = _PageUnit(kind="section", lines=[line])
        elif current is None:
            current = _PageUnit(kind="unknown", lines=[line])
        elif current.kind == "section":
            units.append(current)
            current = _PageUnit(kind="unknown", lines=[line])
        else:
            current.lines.append(line)
    if current is not None:
        units.append(current)
    return units


def _is_descendant_clause(clause: str, parent: str) -> bool:
    return clause.startswith(f"{parent}.")


def _is_heading_only(unit: _PageUnit, next_unit: _PageUnit | None) -> bool:
    if unit.kind != "clause" or len(unit.lines) != 1 or next_unit is None:
        return False
    match = CLAUSE_PATTERN.match(unit.lines[0])
    return bool(
        match
        and not re.search(r"[.!?;:]$", match.group(2).strip())
        and next_unit.kind == "clause"
        and _is_descendant_clause(next_unit.clause_number, unit.clause_number)
    )


def _parent_headings(
    clause_number: str, context: _HeadingContext
) -> list[str]:
    parents = [
        (number, heading)
        for number, heading in context.clause_headings.items()
        if _is_descendant_clause(clause_number, number)
    ]
    parents.sort(key=lambda item: len(item[0]))
    return context.section_headings + [heading for _, heading in parents]


def _chunk_segment(
    text: str,
    *,
    page: int,
    clause_number: str,
    match_format: str,
    parent_headings: list[str],
    chunk_size: int,
    chunk_overlap: int,
    max_tokens: int,
    token_counter: Callable[[str], int],
) -> list[Chunk]:
    prefix = "\n".join(parent_headings)
    words = list(WORD_PATTERN.finditer(text))
    chunks: list[Chunk] = []
    start = 0
    while start < len(words):
        high = min(start + chunk_size, len(words))
        low = start + 1
        best_end = start
        while low <= high:
            middle = (low + high) // 2
            body = text[words[start].start() : words[middle - 1].end()]
            candidate = f"{prefix}\n{body}" if prefix else body
            if token_counter(candidate) <= max_tokens:
                best_end = middle
                low = middle + 1
            else:
                high = middle - 1
        if best_end == start:
            raise ValueError(
                f"Parent heading or a single word in clause {clause_number} "
                f"exceeds the {max_tokens}-token limit"
            )

        body = text[words[start].start() : words[best_end - 1].end()]
        chunks.append(
            Chunk(
                text=f"{prefix}\n{body}" if prefix else body,
                page=page,
                clause_number=clause_number,
                match_format=match_format,
            )
        )
        if best_end == len(words):
            break
        overlap = min(chunk_overlap, best_end - start - 1)
        start = best_end - overlap
    return chunks


def chunk_text(
    text: str,
    *,
    page: int,
    match_format: str,
    chunk_size: int = 800,
    chunk_overlap: int = 120,
    max_tokens: int = 256,
    token_counter: Callable[[str], int] | None = None,
) -> list[Chunk]:
    """Split page text at clauses and keep each overlapping chunk within its token limit."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than zero")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be non-negative and less than chunk_size")
    if max_tokens <= 0:
        raise ValueError("max_tokens must be greater than zero")
    if token_counter is None:
        token_counter = lambda value: len(WORD_PATTERN.findall(value))

    context = _HeadingContext(section_headings=[], clause_headings={})
    chunks = _chunk_page(
        text,
        page=page,
        match_format=match_format,
        context=context,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        max_tokens=max_tokens,
        token_counter=token_counter,
    )
    return chunks


def _chunk_page(
    text: str,
    *,
    page: int,
    match_format: str,
    context: _HeadingContext,
    chunk_size: int,
    chunk_overlap: int,
    max_tokens: int,
    token_counter: Callable[[str], int],
) -> list[Chunk]:
    units = _page_units(_clean_page_text(text))
    chunks: list[Chunk] = []
    for index, unit in enumerate(units):
        if unit.kind == "section":
            heading = " ".join(unit.lines)
            starts_new_section = bool(
                NUMBERED_HEADING_PATTERN.fullmatch(heading)
                or APPENDIX_HEADING_PATTERN.match(heading)
                or not context.last_was_section
            )
            if starts_new_section:
                if (
                    NUMBERED_HEADING_PATTERN.fullmatch(heading)
                    and context.section_headings
                    and APPENDIX_HEADING_PATTERN.match(
                        context.section_headings[0]
                    )
                ):
                    context.section_headings.append(heading)
                else:
                    context.section_headings = [heading]
                context.clause_headings.clear()
            else:
                context.section_headings.append(heading)
            context.last_was_section = True
            continue

        context.last_was_section = False
        if unit.kind == "clause" and _is_heading_only(
            unit, units[index + 1] if index + 1 < len(units) else None
        ):
            context.clause_headings[unit.clause_number] = " ".join(unit.lines)
            continue

        segment = "\n".join(unit.lines)
        clause_number = unit.clause_number if unit.kind == "clause" else "Unknown"
        chunks.extend(
            _chunk_segment(
                segment,
                page=page,
                clause_number=clause_number,
                match_format=match_format,
                parent_headings=_parent_headings(clause_number, context),
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
                max_tokens=max_tokens,
                token_counter=token_counter,
            )
        )
    return chunks


def iter_pdf_chunks(
    pdf_path: Path,
    *,
    chunk_size: int,
    chunk_overlap: int,
    max_tokens: int,
    token_counter: Callable[[str], int],
) -> Iterable[Chunk]:
    """Yield chunks from each page of a playing-conditions PDF."""
    match_format = match_format_for(pdf_path.name)
    reader = PdfReader(str(pdf_path))
    context = _HeadingContext(section_headings=[], clause_headings={})
    for page_number, page in enumerate(reader.pages, start=1):
        if page_number == 1:
            continue
        text = page.extract_text() or ""
        yield from _chunk_page(
            text,
            page=page_number,
            match_format=match_format,
            context=context,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            max_tokens=max_tokens,
            token_counter=token_counter,
        )


def stable_chunk_id(filename: str, chunk: Chunk) -> str:
    """Create a stable ID from source identity and chunk content."""
    identity = "\0".join(
        (Path(filename).name, str(chunk.page), chunk.clause_number, chunk.text)
    )
    return hashlib.sha256(identity.encode("utf-8")).hexdigest()


def ingest() -> int:
    import chromadb
    from dotenv import load_dotenv
    from sentence_transformers import SentenceTransformer

    load_dotenv(PROJECT_ROOT / ".env")
    chunk_size = int(os.getenv("CHUNK_SIZE", "800"))
    chunk_overlap = int(os.getenv("CHUNK_OVERLAP", "120"))
    persist_directory = os.getenv("CHROMA_PERSIST_DIRECTORY", "chroma_db")
    if not Path(persist_directory).is_absolute():
        persist_directory = str(PROJECT_ROOT / persist_directory)

    pdf_paths = sorted(DATA_DIRECTORY.glob("*.pdf"))
    if not pdf_paths:
        raise FileNotFoundError(f"No PDF files found in {DATA_DIRECTORY}")

    model_name = os.getenv(
        "EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
    )
    model = SentenceTransformer(model_name)
    max_tokens = model.max_seq_length
    token_counter = lambda text: len(
        model.tokenizer.encode(text, add_special_tokens=True, truncation=False)
    )
    client = chromadb.PersistentClient(path=persist_directory)
    collection = client.get_or_create_collection(
        name=os.getenv("CHROMA_COLLECTION_NAME", "cricket_rules")
    )

    documents: list[str] = []
    ids: list[str] = []
    metadatas: list[dict[str, str | int]] = []
    for pdf_path in pdf_paths:
        for chunk in iter_pdf_chunks(
            pdf_path,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            max_tokens=max_tokens,
            token_counter=token_counter,
        ):
            documents.append(chunk.text)
            ids.append(stable_chunk_id(pdf_path.name, chunk))
            metadatas.append(
                {
                    "file_name": pdf_path.name,
                    "page": chunk.page,
                    "clause_number": chunk.clause_number,
                    "match_format": chunk.match_format,
                }
            )
        print(f"Prepared chunks from {pdf_path.name}")

    batch_size = 64
    for start in range(0, len(documents), batch_size):
        end = start + batch_size
        embeddings = model.encode(
            documents[start:end], show_progress_bar=False
        ).tolist()
        collection.upsert(
            ids=ids[start:end],
            documents=documents[start:end],
            metadatas=metadatas[start:end],
            embeddings=embeddings,
        )

    current_ids = set(ids)
    existing_ids = collection.get(include=[])["ids"]
    stale_ids = [chunk_id for chunk_id in existing_ids if chunk_id not in current_ids]
    for start in range(0, len(stale_ids), 500):
        collection.delete(ids=stale_ids[start : start + 500])

    print(
        f"Upserted {len(documents)} chunks into collection '{collection.name}' "
        f"and removed {len(stale_ids)} stale chunks"
    )
    return len(documents)


if __name__ == "__main__":
    ingest()
