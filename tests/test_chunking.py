import pytest

from app.ingest import (
    _clean_page_text,
    chunk_text,
    match_format_for,
    stable_chunk_id,
)


def test_chunk_text_splits_with_overlap_and_retains_metadata():
    chunks = chunk_text(
        "1.1 First clause " + " ".join(f"word{i}" for i in range(12)),
        page=4,
        match_format="TEST",
        chunk_size=6,
        chunk_overlap=2,
    )

    assert len(chunks) == 4
    assert chunks[0].text.split()[-2:] == chunks[1].text.split()[:2]
    assert all(chunk.page == 4 for chunk in chunks)
    assert all(chunk.match_format == "TEST" for chunk in chunks)
    assert all(chunk.clause_number == "1.1" for chunk in chunks)


def test_chunk_text_returns_empty_for_blank_page():
    assert chunk_text("  \n", page=1, match_format="ODI") == []


def test_chunk_text_splits_at_clause_boundaries_and_token_limit():
    text = (
        "1.1 Alpha beta gamma delta epsilon zeta eta theta iota kappa\n"
        "1.2 Next clause contains a few words"
    )
    chunks = chunk_text(
        text,
        page=7,
        match_format="ODI",
        chunk_overlap=1,
        max_tokens=7,
        token_counter=lambda value: len(value.split()) + 2,
    )

    assert all(len(chunk.text.split()) + 2 <= 7 for chunk in chunks)
    assert {chunk.clause_number for chunk in chunks} == {"1.1", "1.2"}
    assert all(
        not ("Next clause" in chunk.text and chunk.clause_number == "1.1")
        for chunk in chunks
    )


def test_heading_only_clause_is_merged_into_children_within_token_limit():
    text = (
        "1 THE PLAYERS\n"
        "1.1 Number of players\n"
        "A match is played between two sides, each of 11 players.\n"
        "1.2 Nomination and replacement of players\n"
        "1.2.1 Captains shall nominate players and substitute fielders in writing."
    )
    token_counter = lambda value: len(value.split()) + 2
    chunks = chunk_text(
        text,
        page=4,
        match_format="TEST",
        chunk_overlap=0,
        max_tokens=14,
        token_counter=token_counter,
    )

    assert all(token_counter(chunk.text) <= 14 for chunk in chunks)
    assert all(chunk.clause_number != "1.2" for chunk in chunks)
    child_chunks = [chunk for chunk in chunks if chunk.clause_number == "1.2.1"]
    assert child_chunks
    assert all(
        chunk.text.startswith(
            "1 THE PLAYERS\n1.2 Nomination and replacement of players\n"
        )
        for chunk in child_chunks
    )


def test_clean_page_text_removes_contents_and_running_matter():
    contents_page = (
        "1. The Players................................4\n"
        "2. The Umpires...............................6\n"
        "3. The Scorers................................10"
    )
    page_with_footer = (
        "ICC MEN'S TEST MATCH PLAYING CONDITIONS\n"
        "1.1 Number of players\n"
        "A match has eleven players.\n"
        "42"
    )

    assert _clean_page_text(contents_page) == ""
    cleaned = _clean_page_text(page_with_footer)
    assert "ICC MEN'S" not in cleaned
    assert "42" not in cleaned
    assert "A match has eleven players." in cleaned


def test_parenthetical_clause_reference_is_not_a_standalone_clause():
    chunks = chunk_text(
        "27 THE WICKET-KEEPER\n"
        "27.1 Protective equipment\n"
        "The wicket-keeper has special equipment. See also\n"
        "28.5 (Fielders not to encroach on pitch).",
        page=44,
        match_format="ODI",
    )

    assert len(chunks) == 1
    assert chunks[0].clause_number == "27.1"
    assert "28.5 (Fielders not to encroach on pitch)." in chunks[0].text


@pytest.mark.parametrize(
    ("filename", "expected"),
    [
        ("icc-test.pdf", "TEST"),
        ("icc-odi.pdf", "ODI"),
        ("icc-t20i.pdf", "T20I"),
    ],
)
def test_match_format_for_supported_files(filename, expected):
    assert match_format_for(filename) == expected


def test_stable_chunk_id_is_repeatable_and_content_sensitive():
    first = chunk_text("Rule text", page=2, match_format="ODI")[0]
    same = chunk_text("Rule text", page=2, match_format="ODI")[0]
    changed = chunk_text("Different rule", page=2, match_format="ODI")[0]

    assert stable_chunk_id("icc-odi.pdf", first) == stable_chunk_id("icc-odi.pdf", same)
    assert stable_chunk_id("icc-odi.pdf", first) != stable_chunk_id(
        "icc-odi.pdf", changed
    )


@pytest.mark.parametrize(
    ("chunk_size", "chunk_overlap"),
    [(0, 0), (3, -1), (3, 3)],
)
def test_chunk_text_rejects_invalid_chunk_configuration(chunk_size, chunk_overlap):
    with pytest.raises(ValueError):
        chunk_text(
            "Some text",
            page=1,
            match_format="TEST",
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )
