"""Migration Qdrant local -> serveur : copie fidele, sans reindexation, source intacte (cible simulee en memoire)."""
import importlib.util
import sys
from pathlib import Path

import pytest

qdrant = pytest.importorskip("qdrant_client")
from qdrant_client import QdrantClient, models

spec = importlib.util.spec_from_file_location("migrate_q", Path(__file__).resolve().parents[1] / "scripts" / "migrate_qdrant_local_to_server.py")
mig = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mig)


def seeded(path, n=40, dim=8):
    src = QdrantClient(path=str(path))
    src.create_collection("c", vectors_config=models.VectorParams(size=dim, distance=models.Distance.COSINE))
    src.upsert("c", points=[models.PointStruct(id=i + 1, vector=[(i + j) % 7 / 7 for j in range(dim)],
                                               payload={"chunk_id": f"k{i}", "company": "Z" if i % 2 else "Y", "fiscal_year": 2020 + i % 5, "doc_name": f"d{i % 3}"})
                            for i in range(n)])
    return src


def test_migration_copies_every_point_with_identical_vectors_and_payload(tmp_path):
    src, dst = seeded(tmp_path / "q"), QdrantClient(":memory:")
    rep = mig.migrate(src, dst, "c", batch=7)
    assert rep["source_points"] == rep["target_points"] == rep["copied"] == 40 and rep["verified_sample"] == 40
    assert dst.retrieve("c", [3], with_payload=True)[0].payload["chunk_id"] == "k2"
    assert src.count("c", exact=True).count == 40                      # la source n'est pas modifiee


def test_dry_run_writes_nothing_and_non_empty_target_is_never_overwritten(tmp_path):
    src, dst = seeded(tmp_path / "q"), QdrantClient(":memory:")
    assert mig.migrate(src, dst, "c", dry_run=True)["copied"] == 0 and not dst.get_collections().collections
    mig.migrate(src, dst, "c")
    with pytest.raises(SystemExit):
        mig.migrate(src, dst, "c")
