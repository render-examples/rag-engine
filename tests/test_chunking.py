from dataclasses import replace

from app.chunking import ConsecutiveUnitChunker
from app.config import ChunkingConfig, load_config
from app.models import ContentUnit, SourceLocator


def unit(sequence: int, words: int) -> ContentUnit:
    return ContentUnit(
        sequence=sequence,
        text=" ".join([f"word{sequence}"] * words),
        author=f"Author {sequence % 2}",
        locator=SourceLocator({"unit": sequence}),
    )


def test_chunker_preserves_ranges_authors_and_overlap():
    chunker = ConsecutiveUnitChunker(
        ChunkingConfig(
            strategy="consecutive_units",
            target_tokens=100,
            overlap_tokens=25,
            minimum_tokens=20,
        )
    )
    chunks = chunker.chunk([unit(index, 30) for index in range(1, 7)])
    assert len(chunks) >= 3
    assert chunks[0].start_unit_sequence == 1
    assert chunks[-1].end_unit_sequence == 6
    assert chunks[1].start_unit_sequence <= chunks[0].end_unit_sequence
    assert "Author" in chunks[0].text
    assert chunks[0].locator.value["start"] == {"unit": 1}
    assert all(chunk.content_hash for chunk in chunks)


def test_oversized_unit_respects_prefix_and_reserved_capacity():
    config = load_config()
    embedding = replace(
        config.embedding,
        document_prefix="document: ",
        input_reserve_tokens=16,
        model_artifact=replace(
            config.embedding.model_artifact,
            context_tokens=96,
        ),
    )
    chunker = ConsecutiveUnitChunker(config.chunking, embedding)
    source = "Sentence one is long enough. " * 30
    chunks = chunker.chunk(
        [
            ContentUnit(
                sequence=1,
                text=source,
                locator=SourceLocator({"unit": 1}),
            )
        ]
    )

    assert len(chunks) > 1
    budget = embedding.model_artifact.context_tokens - embedding.input_reserve_tokens
    assert all(
        len(f"{embedding.document_prefix}{chunk.text}".encode()) <= budget for chunk in chunks
    )
    ranges = [chunk.locator.value["start"]["character_range"] for chunk in chunks]
    assert ranges[0]["start"] == 0
    assert ranges[-1]["end"] == len(source.rstrip())
    assert all(chunk.token_estimate > 0 for chunk in chunks)


def test_repeated_passages_have_distinct_span_hashes():
    config = load_config()
    chunker = ConsecutiveUnitChunker(
        replace(
            config.chunking,
            target_tokens=50,
            minimum_tokens=1,
            overlap_tokens=0,
        ),
        config.embedding,
    )
    repeated = "The same cited passage. " * 20
    chunks = chunker.chunk(
        [
            ContentUnit(
                sequence=1,
                text=repeated,
                locator=SourceLocator({"unit": 1}),
            ),
            ContentUnit(
                sequence=2,
                text=repeated,
                locator=SourceLocator({"unit": 2}),
            ),
        ]
    )

    hashes = [chunk.content_hash for chunk in chunks]
    assert len(hashes) == len(set(hashes))
    assert {chunk.start_unit_sequence for chunk in chunks} == {1, 2}
