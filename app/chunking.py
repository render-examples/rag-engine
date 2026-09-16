"""Source-neutral citation-preserving content chunking."""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Sequence
from dataclasses import dataclass

from app.config import ChunkingConfig, EmbeddingConfig
from app.models import Chunk, ContentUnit, SourceLocator


def estimate_tokens(text: str) -> int:
    words = len(re.findall(r"\S+", text))
    return max(1, round(words / 0.75))


class ConsecutiveUnitChunker:
    def __init__(
        self,
        config: ChunkingConfig,
        embedding: EmbeddingConfig | None = None,
    ) -> None:
        self.config = config
        self.embedding = embedding

    @property
    def hard_input_bytes(self) -> int | None:
        if self.embedding is None:
            return None
        return self.embedding.model_artifact.context_tokens - self.embedding.input_reserve_tokens

    @property
    def hard_chunk_bytes(self) -> int | None:
        if self.hard_input_bytes is None or self.embedding is None:
            return None
        return self.hard_input_bytes - len(self.embedding.document_prefix.encode())

    def _segments(self, units: Sequence[ContentUnit]) -> list[_Segment]:
        segments: list[_Segment] = []
        for unit in units:
            segments.extend(self._split_unit(unit))
        return segments

    def _split_unit(self, unit: ContentUnit) -> list[_Segment]:
        raw = unit.text
        stripped = raw.strip()
        if not stripped:
            return []
        leading = len(raw) - len(raw.lstrip())
        prefix = f"{unit.author}: " if unit.author else ""
        hard_bytes = self.hard_input_bytes
        if hard_bytes is None:
            return [
                _Segment(
                    unit.sequence,
                    prefix + stripped,
                    SourceLocator(unit.locator.value),
                )
            ]

        text_budget = self.hard_chunk_bytes
        assert text_budget is not None
        content_budget = text_budget - len(prefix.encode())
        if content_budget <= 0:
            raise ValueError("embedding document_prefix and author exceed the hard input budget")

        pieces: list[_Segment] = []
        start = 0
        while start < len(stripped):
            end = _maximum_utf8_end(stripped, start, content_budget)
            if end == start:
                raise ValueError("embedding input budget cannot fit one character")
            if end < len(stripped):
                end = _sensible_boundary(stripped, start, end)
            piece = stripped[start:end]
            left_trim = len(piece) - len(piece.lstrip())
            right_trim = len(piece.rstrip())
            piece_start = start + left_trim
            piece_end = start + right_trim
            if piece_start < piece_end:
                locator = {
                    **unit.locator.value,
                    "character_range": {
                        "start": leading + piece_start,
                        "end": leading + piece_end,
                    },
                }
                pieces.append(
                    _Segment(
                        unit.sequence,
                        prefix + stripped[piece_start:piece_end],
                        SourceLocator(locator),
                    )
                )
            start = end
        return pieces

    def chunk(self, units: Sequence[ContentUnit]) -> list[Chunk]:
        ordered = sorted(units, key=lambda unit: unit.sequence)
        segments = self._segments(ordered)
        if not segments:
            return []

        groups: list[list[_Segment]] = []
        current: list[_Segment] = []
        current_tokens = 0
        for segment in segments:
            segment_tokens = estimate_tokens(segment.text)
            over_hard_limit = (
                self.hard_chunk_bytes is not None
                and _group_bytes(current, segment) > self.hard_chunk_bytes
            )
            if current and (
                over_hard_limit
                or (
                    current_tokens >= self.config.minimum_tokens
                    and current_tokens + segment_tokens > self.config.target_tokens
                )
            ):
                groups.append(current)
                overlap: list[_Segment] = []
                overlap_tokens = 0
                for previous in reversed(current):
                    candidate_tokens = estimate_tokens(previous.text)
                    if overlap and overlap_tokens + candidate_tokens > self.config.overlap_tokens:
                        break
                    if self.config.overlap_tokens == 0:
                        break
                    overlap.insert(0, previous)
                    overlap_tokens += candidate_tokens
                current = overlap
                current_tokens = overlap_tokens
                while (
                    current
                    and self.hard_chunk_bytes is not None
                    and _group_bytes(current, segment) > self.hard_chunk_bytes
                ):
                    current_tokens -= estimate_tokens(current.pop(0).text)
            current.append(segment)
            current_tokens += segment_tokens
        if current:
            groups.append(current)

        chunks: list[Chunk] = []
        for sequence, group in enumerate(groups, start=1):
            text = "\n".join(segment.text for segment in group)
            locator = SourceLocator(
                {
                    "start": group[0].locator.value,
                    "end": group[-1].locator.value,
                }
            )
            identity = json.dumps(
                {
                    "text": text,
                    "start_unit_sequence": group[0].unit_sequence,
                    "end_unit_sequence": group[-1].unit_sequence,
                    "locator": locator.value,
                },
                sort_keys=True,
            )
            chunks.append(
                Chunk(
                    sequence=sequence,
                    text=text,
                    token_estimate=estimate_tokens(text),
                    start_unit_sequence=group[0].unit_sequence,
                    end_unit_sequence=group[-1].unit_sequence,
                    locator=locator,
                    content_hash=hashlib.sha256(identity.encode()).hexdigest(),
                )
            )
        return chunks


@dataclass(frozen=True)
class _Segment:
    unit_sequence: int
    text: str
    locator: SourceLocator


def _maximum_utf8_end(text: str, start: int, byte_budget: int) -> int:
    used = 0
    end = start
    while end < len(text):
        size = len(text[end].encode())
        if used + size > byte_budget:
            break
        used += size
        end += 1
    return end


def _sensible_boundary(text: str, start: int, maximum: int) -> int:
    window = text[start:maximum]
    candidates = [
        match.end()
        for match in re.finditer(r"\n\n+|\n|(?<=[.!?])\s+|\s+", window)
        if match.end() >= max(1, len(window) // 2)
    ]
    return start + candidates[-1] if candidates else maximum


def _group_bytes(current: list[_Segment], candidate: _Segment) -> int:
    return len("\n".join([*(item.text for item in current), candidate.text]).encode())
