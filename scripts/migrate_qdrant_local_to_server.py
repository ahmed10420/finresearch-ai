"""Copie une collection Qdrant LOCALE vers un serveur Qdrant (Docker) SANS recalculer les embeddings.

La source est ouverte en LECTURE SEULE (aucune ecriture, data/ n'est pas modifie). Fermez d'abord l'application :
le stockage local est verrouille par un seul processus.

    python scripts/migrate_qdrant_local_to_server.py --target-url http://localhost:6333 --dry-run
    python scripts/migrate_qdrant_local_to_server.py --target-url http://localhost:6333
Puis, pour utiliser le serveur :   set QDRANT_URL=http://localhost:6333   (aucun changement de code)

Verifications : meme nombre de points, memes identifiants, vecteurs et payloads identiques sur un echantillon.
Index de payload crees sur company / fiscal_year / doc_name (filtres des agents). Non teste ici contre un serveur Docker reel.
"""
from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path


def _vector_params(src, collection):
    params = src.get_collection(collection).config.params.vectors
    if isinstance(params, dict):
        raise SystemExit("Collection a vecteurs nommes : non supportee par ce script (le projet utilise un vecteur unique).")
    return params


def migrate(src, dst, collection: str, batch: int = 256, sample: int = 50, dry_run: bool = False) -> dict:
    from qdrant_client import models

    total = src.count(collection, exact=True).count
    report = {"source_points": total, "copied": 0, "target_points": None, "verified_sample": 0}
    if dry_run:
        return report
    params = _vector_params(src, collection)
    names = {c.name for c in dst.get_collections().collections}
    if collection in names and dst.count(collection, exact=True).count not in (0,):
        raise SystemExit(f"La collection '{collection}' existe deja et n'est pas vide sur la cible : abandon (rien n'est ecrase).")
    if collection not in names:
        dst.create_collection(collection, vectors_config=models.VectorParams(size=params.size, distance=params.distance))
    offset = None
    while True:
        points, offset = src.scroll(collection, limit=batch, offset=offset, with_payload=True, with_vectors=True)
        if not points:
            break
        dst.upsert(collection, points=[models.PointStruct(id=p.id, vector=p.vector, payload=p.payload) for p in points], wait=True)
        report["copied"] += len(points)
        print(f"\r{report['copied']}/{total} points copies", end="", file=sys.stderr)
        if offset is None:
            break
    print(file=sys.stderr)
    for field in ("company", "fiscal_year", "doc_name"):
        try:
            schema = models.PayloadSchemaType.INTEGER if field == "fiscal_year" else models.PayloadSchemaType.KEYWORD
            dst.create_payload_index(collection, field_name=field, field_schema=schema)
        except Exception as exc:          # le mode local n'a pas d'index de payload : sans effet
            print(f"(index {field} ignore: {type(exc).__name__})", file=sys.stderr)
    report["target_points"] = dst.count(collection, exact=True).count
    if report["target_points"] != total:
        raise SystemExit(f"ECHEC : {total} points a la source, {report['target_points']} sur la cible.")
    ids = [p.id for p in src.scroll(collection, limit=min(total, 5000), with_payload=False, with_vectors=False)[0]]
    for pid in random.Random(0).sample(ids, min(sample, len(ids))):
        a = src.retrieve(collection, [pid], with_vectors=True, with_payload=True)[0]
        b = dst.retrieve(collection, [pid], with_vectors=True, with_payload=True)[0]
        if a.payload != b.payload or max(abs(x - y) for x, y in zip(a.vector, b.vector)) > 1e-6:
            raise SystemExit(f"ECHEC : le point {pid} differe entre la source et la cible.")
        report["verified_sample"] += 1
    return report


def main() -> None:
    from qdrant_client import QdrantClient

    from finresearch.config import settings

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source-path", default=str(settings.qdrant_path))
    ap.add_argument("--target-url", required=True)
    ap.add_argument("--collection", default=settings.collection)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    if not Path(a.source_path).exists():
        raise SystemExit(f"Source introuvable: {a.source_path}")
    src, dst = QdrantClient(path=a.source_path), QdrantClient(url=a.target_url)
    try:
        print(migrate(src, dst, a.collection, a.batch, dry_run=a.dry_run))
    finally:
        src.close()
        dst.close()


if __name__ == "__main__":
    main()
