"""
SOP knowledge base: chunk markdown manuals, embed with the shared NLP embedder and upsert into
`sop_documents` (pgvector). Retrieval = cosine ANN over HNSW + fault-tag / kVA-aware re-ranking.
"""

from __future__ import annotations

import hashlib
import logging
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import orjson
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import Session

from app.config import get_settings, resolve_path
from app.modules.nlp.embedder import get_embedder

logger = logging.getLogger(__name__)
settings = get_settings()

_SLUG_RE = re.compile(r"[^a-z0-9]+")
TAG_MATCH_BOOST = 0.15


@dataclass
class SopChunk:
    chunk_id: str
    doc_id: str
    doc_title: str
    section: str
    authority: str
    fault_tags: list[str]
    kva_min: int
    kva_max: int
    content: str
    steps: list[str] = field(default_factory=list)
    spares: list[str] = field(default_factory=list)
    is_safety_lockout: bool = False

    @property
    def embed_text(self) -> str:
        return f"{self.doc_title}. {self.section}. {' '.join(self.fault_tags)}. {self.content} {' '.join(self.steps)}"

    @property
    def content_hash(self) -> str:
        return hashlib.sha256(orjson.dumps(self.__dict__, option=orjson.OPT_SORT_KEYS)).hexdigest()


def sop_dir() -> Path:
    return resolve_path(settings.DATA_DIR) / "sop"


class SopParseError(ValueError):
    pass


def parse_sop_markdown(raw: str, source: str = "<string>") -> list[SopChunk]:
    raw = raw.replace("\r\n", "\n").lstrip("\ufeff")
    m = re.match(r"^---\n(.*?)\n---\n(.*)$", raw, re.DOTALL)
    if not m:
        raise SopParseError(f"{source}: missing '---' front-matter header")
    header = dict(line.split(":", 1) for line in m.group(1).splitlines() if ":" in line)
    header = {k.strip(): v.strip() for k, v in header.items()}
    if not header.get("doc_id"):
        raise SopParseError(f"{source}: front-matter has no doc_id")
    doc_id = header["doc_id"]
    chunks: list[SopChunk] = []
    for block in re.split(r"^## ", m.group(2), flags=re.MULTILINE)[1:]:
        lines = block.strip().splitlines()
        section = lines[0].strip()
        meta: dict[str, str] = {}
        body: list[str] = []
        steps: list[str] = []
        in_steps = False
        for line in lines[1:]:
            s = line.strip()
            if not s:
                continue
            if in_steps and s.startswith("- "):
                steps.append(s[2:].strip())
                continue
            if s == "steps:":
                in_steps = True
                continue
            km = re.match(r"^(fault_tags|kva|safety_lockout|spares):\s*(.*)$", s)
            if km and not in_steps:
                meta[km.group(1)] = km.group(2)
            else:
                body.append(s)
        kva_lo, kva_hi = (meta.get("kva", "0-100000").split("-") + ["100000"])[:2]
        spares = [x.strip() for x in meta.get("spares", "").split(";") if x.strip() and x.strip().lower() != "none"]
        chunks.append(
            SopChunk(
                chunk_id=f"{doc_id}#{_SLUG_RE.sub('-', section.lower()).strip('-')[:60]}",
                doc_id=doc_id,
                doc_title=header.get("title", doc_id),
                section=section,
                authority=header.get("authority", "PHASOR sample SOP"),
                fault_tags=[t.strip() for t in meta.get("fault_tags", "ALL").split(",") if t.strip()],
                kva_min=int(kva_lo),
                kva_max=int(kva_hi),
                content=" ".join(body),
                steps=steps,
                spares=spares,
                is_safety_lockout=meta.get("safety_lockout", "false").lower() == "true",
            )
        )
    return chunks


def load_sop_corpus(directory: Path | None = None) -> list[SopChunk]:
    d = directory or sop_dir()
    out: list[SopChunk] = []
    for path in sorted(d.glob("*.md")):
        if path.name.lower() == "readme.md":
            continue
        try:
            out.extend(parse_sop_markdown(path.read_text(encoding="utf-8"), source=path.name))
        except SopParseError as exc:
            logger.error("Skipping SOP file: %s", exc)
    return out


def ingest_sop_corpus(sync_db: Session, directory: Path | None = None) -> dict[str, Any]:
    """Idempotent upsert: re-embeds only chunks whose content or embedder changed; prunes removed chunks."""
    chunks = load_sop_corpus(directory)
    if not chunks:
        # A wrong DATA_DIR / empty mount must never wipe the existing index via the prune step below.
        raise RuntimeError(f"No SOP chunks parsed from {directory or sop_dir()}; refusing to ingest (index left untouched)")
    embedder = get_embedder()
    existing = {
        r["chunk_id"]: (r["content_hash"], r["embed_model"])
        for r in sync_db.execute(text("SELECT chunk_id, content_hash, embed_model FROM sop_documents")).mappings()
    }
    todo = [c for c in chunks if existing.get(c.chunk_id) != (c.content_hash, embedder.model_name)]
    vectors = embedder.encode([c.embed_text for c in todo]) if todo else []
    for c, v in zip(todo, vectors):
        sync_db.execute(
            text(
                """
                INSERT INTO sop_documents (chunk_id, doc_id, doc_title, section, source_authority, fault_tags,
                    kva_min, kva_max, content, steps, spares, is_safety_lockout, content_hash, embed_model, embedding)
                VALUES (:chunk_id, :doc_id, :doc_title, :section, :authority, :tags, :kmin, :kmax, :content,
                    CAST(:steps AS jsonb), :spares, :safety, :hash, :model, CAST(:emb AS vector))
                ON CONFLICT (chunk_id) DO UPDATE SET
                    doc_id = EXCLUDED.doc_id, doc_title = EXCLUDED.doc_title, section = EXCLUDED.section,
                    source_authority = EXCLUDED.source_authority, fault_tags = EXCLUDED.fault_tags,
                    kva_min = EXCLUDED.kva_min, kva_max = EXCLUDED.kva_max, content = EXCLUDED.content,
                    steps = EXCLUDED.steps, spares = EXCLUDED.spares, is_safety_lockout = EXCLUDED.is_safety_lockout,
                    content_hash = EXCLUDED.content_hash, embed_model = EXCLUDED.embed_model,
                    embedding = EXCLUDED.embedding, created_at = now()
                """
            ),
            {
                "chunk_id": c.chunk_id,
                "doc_id": c.doc_id,
                "doc_title": c.doc_title,
                "section": c.section,
                "authority": c.authority,
                "tags": c.fault_tags,
                "kmin": c.kva_min,
                "kmax": c.kva_max,
                "content": c.content,
                "steps": orjson.dumps(c.steps).decode(),
                "spares": c.spares,
                "safety": c.is_safety_lockout,
                "hash": c.content_hash,
                "model": embedder.model_name,
                "emb": _vec_literal(v),
            },
        )
    keep = [c.chunk_id for c in chunks]
    pruned = sync_db.execute(
        text("DELETE FROM sop_documents WHERE NOT (chunk_id = ANY(:keep))"), {"keep": keep}
    ).rowcount
    sync_db.commit()
    result = {"chunks_total": len(chunks), "embedded": len(todo), "pruned": int(pruned or 0), "embed_model": embedder.model_name}
    logger.info("SOP ingest: %s", result)
    return result


def _vec_literal(v: Any) -> str:
    return "[" + ",".join(f"{float(x):.6f}" for x in v) + "]"


_last_index_attempt = 0.0
_INDEX_RETRY_SECONDS = 300.0


async def ensure_sop_index(db: AsyncSession) -> None:
    """Lazily (re)index when the table is empty or embedded with a different model (at most every 5 min)."""
    global _last_index_attempt
    from fastapi.concurrency import run_in_threadpool

    model = (await run_in_threadpool(get_embedder)).model_name
    n = (await db.execute(text("SELECT COUNT(*) FROM sop_documents WHERE embed_model = :m"), {"m": model})).scalar()
    if n or time.monotonic() - _last_index_attempt < _INDEX_RETRY_SECONDS:
        return
    _last_index_attempt = time.monotonic()

    from app.db.session import SyncSessionLocal

    def _run() -> None:
        with SyncSessionLocal() as s:
            ingest_sop_corpus(s)

    try:
        await run_in_threadpool(_run)
    except RuntimeError as exc:
        logger.error("SOP auto-index failed: %s", exc)


async def search_sop_manuals(
    db: AsyncSession,
    fault_type: str,
    kva_rating: int,
    query: str | None = None,
    k: int = 5,
) -> list[dict[str, Any]]:
    """Cosine ANN over pgvector, filtered by kVA range, re-ranked by fault-tag match."""
    await ensure_sop_index(db)
    from fastapi.concurrency import run_in_threadpool

    embedder = await run_in_threadpool(get_embedder)
    q_text = query or f"{fault_type.replace('_', ' ').lower()} inspection repair procedure distribution transformer"
    q_vec = (await run_in_threadpool(embedder.encode, [q_text]))[0]
    rows = (
        await db.execute(
            text(
                """
                SELECT chunk_id, doc_id, doc_title, section, source_authority, fault_tags, content, steps, spares,
                       is_safety_lockout, 1 - (embedding <=> CAST(:q AS vector)) AS similarity
                FROM sop_documents
                WHERE embed_model = :m AND :kva BETWEEN kva_min AND kva_max
                ORDER BY embedding <=> CAST(:q AS vector)
                LIMIT :lim
                """
            ),
            {"q": _vec_literal(q_vec), "m": embedder.model_name, "kva": int(kva_rating), "lim": k * 4},
        )
    ).mappings().all()
    scored = []
    for r in rows:
        tags = set(r["fault_tags"] or [])
        score = float(r["similarity"]) + (TAG_MATCH_BOOST if fault_type in tags else 0.0)
        scored.append({**dict(r), "similarity": round(float(r["similarity"]), 4), "rank_score": round(score, 4)})
    scored.sort(key=lambda x: -x["rank_score"])
    return scored[:k]


async def get_safety_lockout_chunks(db: AsyncSession, kva_rating: int) -> list[dict[str, Any]]:
    await ensure_sop_index(db)
    rows = (
        await db.execute(
            text(
                """
                SELECT chunk_id, doc_id, doc_title, section, source_authority, fault_tags, content, steps, spares,
                       is_safety_lockout, 1.0 AS similarity
                FROM sop_documents
                WHERE is_safety_lockout = TRUE AND embed_model = :m AND :kva BETWEEN kva_min AND kva_max
                ORDER BY chunk_id
                """
            ),
            {"m": get_embedder().model_name, "kva": int(kva_rating)},
        )
    ).mappings().all()
    return [dict(r) for r in rows]


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    from app.db.session import SyncSessionLocal

    with SyncSessionLocal() as s:
        print(ingest_sop_corpus(s))
