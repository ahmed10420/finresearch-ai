"""Corpus indexe : chunks (JSONL) + index dense (Qdrant) + index lexical (BM25)."""
from __future__ import annotations

import json
import re
import uuid
from pathlib import Path

import numpy as np

from ..config import settings
from ..ingestion.docmeta import normalize_name
from ..schemas import Chunk

CHUNKS_FILE = settings.parsed_dir / "chunks.jsonl"


def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+(?:[.,][0-9]+)*", text.lower())


class Embedder:
    """Embeddings multilingues (bge-m3 par defaut). Chargement paresseux."""

    def __init__(self, model_name: str | None = None):
        self.model_name = model_name or settings.embed_model
        self._model = None

    @property
    def model(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            import torch

            gpu = torch.cuda.is_available()

            self._model = SentenceTransformer(
                self.model_name,
                device="cuda" if gpu else "cpu",
                model_kwargs={"torch_dtype": torch.float16} if gpu else {}
            )

            print("[BGE-M3] Device:", self._model.device)
        return self._model

    @property
    def dim(self) -> int:
        return int(self.model.get_sentence_embedding_dimension())

    def encode_passages(self, texts: list[str], batch_size: int = 32) -> np.ndarray:
        return self.model.encode([settings.passage_prefix + t for t in texts], batch_size=1 if str(self.model.device).startswith("cuda") else batch_size,
                                 normalize_embeddings=True, show_progress_bar=len(texts) > 200)

    def encode_query(self, text: str) -> np.ndarray:
        from ..tools.profiling import PROFILE

        with PROFILE.stage("retrieval.embed_query"):
            return self.model.encode(
                [settings.query_prefix + text],
                batch_size=1,
                normalize_embeddings=True
            )[0].astype(np.float32)


class Corpus:
    """Point d'entree unique : ajout de documents, filtres, recherche dense / BM25."""

    def __init__(self, embedder: Embedder | None = None, chunks_file: Path = CHUNKS_FILE):
        self.embedder = embedder or Embedder()
        self.chunks_file = chunks_file
        self.chunks: list[Chunk] = []
        self.by_id: dict[str, Chunk] = {}
        self._bm25 = None
        self._qdrant = None
        if chunks_file.exists():
            for line in chunks_file.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    self._register(Chunk.model_validate_json(line))

    # ------------------------------------------------------------------ registre
    def _register(self, c: Chunk) -> None:
        self.chunks.append(c)
        self.by_id[c.chunk_id] = c

    def docs(self) -> dict[str, dict]:
        out: dict[str, dict] = {}
        for c in self.chunks:
            d = out.setdefault(c.doc_name, {"doc_name": c.doc_name, "company": c.company,
                                            "fiscal_year": c.fiscal_year, "doc_type": c.doc_type, "n_chunks": 0})
            d["n_chunks"] += 1
        return out

    def companies(self) -> list[str]:
        return sorted({c.company for c in self.chunks})

    def resolve_company(self, name: str) -> str | None:
        """Rapproche un nom ecrit par l'utilisateur / le planner d'une entreprise indexee."""
        target = normalize_name(name)
        if not target:
            return None
        known = {normalize_name(c): c for c in self.companies()}
        if target in known:
            return known[target]
        for k, v in known.items():
            if target in k or k in target:
                return v
        return None

    def years_for(self, company: str) -> list[int]:
        return sorted({c.fiscal_year for c in self.chunks if c.company == company and c.fiscal_year})

    def latest_year(self, company: str) -> int | None:
        ys = self.years_for(company)
        return ys[-1] if ys else None

    # ------------------------------------------------------------------ filtres
    @staticmethod
    def match(c: Chunk, filters: dict | None) -> bool:
        if not filters:
            return True
        if (v := filters.get("doc_name")) is not None:
            if c.doc_name not in ([v] if isinstance(v, str) else v):
                return False
        if (v := filters.get("company")) is not None and c.company != v:
            return False
        if (v := filters.get("fiscal_year")) is not None:
            if c.fiscal_year not in ([v] if isinstance(v, int) else v):
                return False
        return True

    # ------------------------------------------------------------------ Qdrant
    @property
    def qdrant(self):
        if self._qdrant is None:
            from qdrant_client import QdrantClient

            if settings.qdrant_url:
                self._qdrant = QdrantClient(url=settings.qdrant_url)
            else:
                settings.qdrant_path.mkdir(parents=True, exist_ok=True)
                self._qdrant = QdrantClient(path=str(settings.qdrant_path))
        return self._qdrant

    def close(self) -> None:
        """Ferme proprement le client Qdrant sans le rouvrir."""
        if self._qdrant is not None:
            self._qdrant.close()
            self._qdrant = None

    @staticmethod
    def _pid(chunk_id: str) -> str:
        return str(uuid.uuid5(uuid.NAMESPACE_URL, chunk_id))

    def _ensure_collection(self) -> None:
        from qdrant_client import models

        names = {c.name for c in self.qdrant.get_collections().collections}
        if settings.collection not in names:
            self.qdrant.create_collection(
                settings.collection,
                vectors_config=models.VectorParams(size=self.embedder.dim, distance=models.Distance.COSINE),
            )

    def add_chunks(self, chunks: list[Chunk], batch: int = 64) -> int:
        from qdrant_client import models

        new = [c for c in chunks if c.chunk_id not in self.by_id]
        if not new:
            return 0
        self._ensure_collection()
        for i in range(0, len(new), batch):
            part = new[i:i + batch]
            vecs = self.embedder.encode_passages([c.contextual() for c in part])
            self.qdrant.upsert(settings.collection, points=[
                models.PointStruct(id=self._pid(c.chunk_id), vector=v.tolist(), payload={"chunk_id": c.chunk_id, "doc_name": c.doc_name, "company": c.company,
                                                    "fiscal_year": c.fiscal_year})
                for c, v in zip(part, vecs)
            ])
        with self.chunks_file.open("a", encoding="utf-8") as f:
            for c in new:
                f.write(c.model_dump_json() + "\n")
                self._register(c)
        self._bm25 = None
        return len(new)

    @staticmethod
    def _qdrant_filter(filters: dict | None):
        from qdrant_client import models

        if not filters:
            return None
        must = []
        if (v := filters.get("doc_name")) is not None:
            vals = [v] if isinstance(v, str) else list(v)
            must.append(models.FieldCondition(key="doc_name", match=models.MatchAny(any=vals)))
        if (v := filters.get("company")) is not None:
            must.append(models.FieldCondition(key="company", match=models.MatchValue(value=v)))
        if (v := filters.get("fiscal_year")) is not None:
            vals = [v] if isinstance(v, int) else list(v)
            must.append(models.FieldCondition(key="fiscal_year", match=models.MatchAny(any=vals)))
        return models.Filter(must=must) if must else None

    def dense_search(self, query: str, k: int, filters: dict | None = None) -> list[tuple[Chunk, float]]:
        from ..tools.profiling import PROFILE

        vec = self.embedder.encode_query(query).tolist()
        with PROFILE.stage("retrieval.dense_qdrant"):
            res = self.qdrant.query_points(settings.collection, query=vec, limit=k,
                                           query_filter=self._qdrant_filter(filters), with_payload=True).points
        return [(self.by_id[p.payload["chunk_id"]], float(p.score)) for p in res if p.payload["chunk_id"] in self.by_id]

    # ------------------------------------------------------------------ BM25
    def bm25_search(self, query: str, k: int, filters: dict | None = None) -> list[tuple[Chunk, float]]:
        from ..tools.profiling import PROFILE

        if self._bm25 is None:
            from rank_bm25 import BM25Okapi

            with PROFILE.stage("retrieval.bm25_build"):      # une fois par processus : tokenisation de tout le corpus
                self._bm25 = BM25Okapi([tokenize(c.contextual()) for c in self.chunks])
        with PROFILE.stage("retrieval.bm25_scores"):
            scores = self._bm25.get_scores(tokenize(query))
            order = np.argsort(-scores)
        out = []
        for i in order:
            if scores[i] <= 0:
                break
            c = self.chunks[i]
            if self.match(c, filters):
                out.append((c, float(scores[i])))
                if len(out) >= k:
                    break
        return out
