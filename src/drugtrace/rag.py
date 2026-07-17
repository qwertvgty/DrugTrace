from __future__ import annotations

import asyncio
import hashlib
import importlib
import logging
import math
import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Any, Protocol, cast

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from drugtrace.config import Settings
from drugtrace.db import Database
from drugtrace.models import Document, DocumentChunk, EvidenceItem, new_id

logger = logging.getLogger(__name__)
TOKEN_PATTERN = re.compile(r"\S+")
WORD_PATTERN = re.compile(r"[A-Za-z0-9_]+")


class EmbeddingProvider(Protocol):
    dimension: int

    def embed(self, texts: Sequence[str]) -> list[list[float]]: ...


class SentenceEncoder(Protocol):
    def encode(self, texts: list[str], *, normalize_embeddings: bool) -> Any: ...


class HashingEmbedder:
    """Deterministic offline fallback with the same dimensional contract as MiniLM."""

    def __init__(self, dimension: int = 384) -> None:
        self.dimension = dimension

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        return [self._embed_one(text) for text in texts]

    def _embed_one(self, text: str) -> list[float]:
        vector = [0.0] * self.dimension
        for token in WORD_PATTERN.findall(text.casefold()):
            digest = hashlib.sha256(token.encode()).digest()
            index = int.from_bytes(digest[:4], "big") % self.dimension
            sign = 1.0 if digest[4] & 1 else -1.0
            vector[index] += sign
        norm = math.sqrt(sum(value * value for value in vector))
        if norm:
            return [value / norm for value in vector]
        return vector


class AutoEmbedder:
    """Uses all-MiniLM-L6-v2 when installed, with a deterministic offline fallback."""

    def __init__(self, settings: Settings) -> None:
        self.dimension = settings.embedding_dimension
        self.model_name = settings.embedding_model_name
        self.backend = settings.embedding_backend
        self._model: SentenceEncoder | None = None
        self._fallback = HashingEmbedder(self.dimension)
        self._fallback_active = self.backend == "hashing"

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        if self._fallback_active:
            return self._fallback.embed(texts)
        try:
            if self._model is None:
                module = importlib.import_module("sentence_transformers")
                model_class = module.SentenceTransformer
                self._model = cast(SentenceEncoder, model_class(self.model_name))
            encoded = self._model.encode(list(texts), normalize_embeddings=True)
            vectors = [list(map(float, row)) for row in encoded]
            if any(len(vector) != self.dimension for vector in vectors):
                raise ValueError("embedding model returned an unexpected dimension")
            return vectors
        except (ImportError, OSError, RuntimeError, ValueError) as exc:
            if self.backend == "sentence_transformers":
                raise RuntimeError(
                    f"unable to load embedding model {self.model_name}: {exc}"
                ) from exc
            logger.warning("using deterministic hashing embeddings: %s", exc)
            self._fallback_active = True
            return self._fallback.embed(texts)


@dataclass(frozen=True)
class RetrievedChunk:
    chunk_id: str
    document_id: str
    evidence_id: str
    content: str
    score: float
    vector_rank: int | None
    keyword_rank: int | None


def chunk_text(text: str, size: int = 800, overlap: int = 120) -> list[str]:
    if size < 1 or overlap < 0 or overlap >= size:
        raise ValueError("chunk size must be positive and overlap must be smaller than size")
    tokens = TOKEN_PATTERN.findall(text)
    if not tokens:
        return []
    chunks: list[str] = []
    start = 0
    while start < len(tokens):
        end = min(len(tokens), start + size)
        chunks.append(" ".join(tokens[start:end]))
        if end == len(tokens):
            break
        start = end - overlap
    return chunks


def reciprocal_rank_fusion(
    ranked_lists: Sequence[Sequence[str]], *, k: int = 60, limit: int = 10
) -> list[tuple[str, float]]:
    scores: dict[str, float] = {}
    for ranked in ranked_lists:
        for rank, item_id in enumerate(ranked, start=1):
            scores[item_id] = scores.get(item_id, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda item: (-item[1], item[0]))[:limit]


def _cosine(left: Sequence[float], right: Sequence[float]) -> float:
    return sum(a * b for a, b in zip(left, right, strict=True))


def _keyword_score(content: str, query: str) -> float:
    terms = set(WORD_PATTERN.findall(query.casefold()))
    if not terms:
        return 0.0
    words = WORD_PATTERN.findall(content.casefold())
    counts = sum(words.count(term) for term in terms)
    return counts / max(1, len(words))


class RagPipeline:
    def __init__(
        self,
        database: Database,
        settings: Settings,
        embedder: EmbeddingProvider | None = None,
    ) -> None:
        self.database = database
        self.settings = settings
        self.embedder = embedder or AutoEmbedder(settings)

    async def normalize(self, run_id: str) -> int:
        async with self.database.sessions() as session:
            evidence = list(
                (
                    await session.scalars(
                        select(EvidenceItem)
                        .where(
                            EvidenceItem.run_id == run_id,
                            EvidenceItem.evidence_type == "literature",
                        )
                        .order_by(EvidenceItem.retrieved_at, EvidenceItem.id)
                    )
                ).all()
            )
            existing = set(
                (
                    await session.scalars(
                        select(Document.evidence_id).where(Document.run_id == run_id)
                    )
                ).all()
            )
            created = 0
            for item in evidence:
                if item.id in existing:
                    continue
                content = "\n\n".join(part for part in (item.title, item.summary) if part.strip())
                session.add(
                    Document(
                        id=new_id(),
                        run_id=run_id,
                        evidence_id=item.id,
                        title=item.title,
                        content=content,
                        metadata_json={
                            "source": item.source,
                            "source_record_id": item.source_record_id,
                            "source_url": item.source_url,
                            "published_at": (
                                item.published_at.isoformat() if item.published_at else None
                            ),
                            "section": "title_and_abstract",
                        },
                    )
                )
                created += 1
            await session.commit()
            return created

    async def index(self, run_id: str) -> int:
        async with self.database.sessions() as session:
            documents = list(
                (
                    await session.scalars(
                        select(Document).where(Document.run_id == run_id).order_by(Document.id)
                    )
                ).all()
            )
            indexed_documents = set(
                (
                    await session.scalars(
                        select(DocumentChunk.document_id)
                        .join(Document, Document.id == DocumentChunk.document_id)
                        .where(Document.run_id == run_id)
                        .distinct()
                    )
                ).all()
            )
            pending: list[tuple[Document, list[str]]] = []
            texts: list[str] = []
            for document in documents:
                if document.id in indexed_documents:
                    continue
                chunks = chunk_text(
                    document.content,
                    self.settings.rag_chunk_tokens,
                    self.settings.rag_chunk_overlap_tokens,
                )
                if chunks:
                    pending.append((document, chunks))
                    texts.extend(chunks)
            if not texts:
                return 0
            vectors = await asyncio.to_thread(self.embedder.embed, texts)
            if len(vectors) != len(texts):
                raise ValueError("embedding provider returned the wrong number of vectors")
            offset = 0
            for document, chunks in pending:
                for index, content in enumerate(chunks):
                    vector = vectors[offset]
                    offset += 1
                    session.add(
                        DocumentChunk(
                            id=new_id(),
                            document_id=document.id,
                            chunk_index=index,
                            content=content,
                            embedding=vector,
                        )
                    )
            await session.commit()
            return len(texts)

    async def retrieve(self, run_id: str, query: str) -> list[RetrievedChunk]:
        query_vector = (await asyncio.to_thread(self.embedder.embed, [query]))[0]
        async with self.database.sessions() as session:
            dialect = session.bind.dialect.name if session.bind is not None else "sqlite"
            if dialect == "postgresql":
                vector_rows: list[tuple[DocumentChunk, Document]]
                keyword_rows: list[tuple[DocumentChunk, Document]]
                vector_rows, keyword_rows = await self._postgres_rankings(
                    session, run_id, query, query_vector
                )
            else:
                result_rows = (
                    await session.execute(
                        select(DocumentChunk, Document)
                        .join(Document, Document.id == DocumentChunk.document_id)
                        .where(Document.run_id == run_id)
                    )
                ).all()
                rows = [(row[0], row[1]) for row in result_rows]
                vector_rows = sorted(
                    rows,
                    key=lambda row: _cosine(row[0].embedding or [], query_vector),
                    reverse=True,
                )[: self.settings.rag_candidate_limit]
                keyword_rows = sorted(
                    rows,
                    key=lambda row: _keyword_score(row[0].content, query),
                    reverse=True,
                )[: self.settings.rag_candidate_limit]
            return self._fuse_rows(vector_rows, keyword_rows)

    async def _postgres_rankings(
        self, session: AsyncSession, run_id: str, query: str, query_vector: list[float]
    ) -> tuple[list[tuple[DocumentChunk, Document]], list[tuple[DocumentChunk, Document]]]:
        vector_distance = DocumentChunk.embedding.cosine_distance(query_vector)
        vector_statement = (
            select(DocumentChunk, Document)
            .join(Document, Document.id == DocumentChunk.document_id)
            .where(Document.run_id == run_id, DocumentChunk.embedding.is_not(None))
            .order_by(vector_distance)
            .limit(self.settings.rag_candidate_limit)
        )
        ts_query = func.plainto_tsquery("english", query)
        ts_document = func.to_tsvector("english", DocumentChunk.content)
        keyword_statement = (
            select(DocumentChunk, Document)
            .join(Document, Document.id == DocumentChunk.document_id)
            .where(Document.run_id == run_id, ts_document.bool_op("@@")(ts_query))
            .order_by(func.ts_rank_cd(ts_document, ts_query).desc())
            .limit(self.settings.rag_candidate_limit)
        )
        vector_rows = [(row[0], row[1]) for row in (await session.execute(vector_statement)).all()]
        keyword_rows = [
            (row[0], row[1]) for row in (await session.execute(keyword_statement)).all()
        ]
        return vector_rows, keyword_rows

    def _fuse_rows(
        self,
        vector_rows: Iterable[tuple[DocumentChunk, Document]],
        keyword_rows: Iterable[tuple[DocumentChunk, Document]],
    ) -> list[RetrievedChunk]:
        vectors = list(vector_rows)
        keywords = list(keyword_rows)
        by_id = {chunk.id: (chunk, document) for chunk, document in [*vectors, *keywords]}
        vector_rank = {chunk.id: rank for rank, (chunk, _) in enumerate(vectors, start=1)}
        keyword_rank = {chunk.id: rank for rank, (chunk, _) in enumerate(keywords, start=1)}
        fused = reciprocal_rank_fusion(
            [list(vector_rank), list(keyword_rank)],
            k=self.settings.rag_rrf_k,
            limit=self.settings.rag_final_limit,
        )
        return [
            RetrievedChunk(
                chunk_id=chunk_id,
                document_id=by_id[chunk_id][0].document_id,
                evidence_id=by_id[chunk_id][1].evidence_id,
                content=by_id[chunk_id][0].content,
                score=score,
                vector_rank=vector_rank.get(chunk_id),
                keyword_rank=keyword_rank.get(chunk_id),
            )
            for chunk_id, score in fused
        ]
