
import argparse
import csv
import json
import os
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

MODES = ("dense", "bm25", "hybrid", "dense_rerank", "hybrid_rerank")


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        for num, line in enumerate(f, 1):
            if line.strip():
                try:
                    yield json.loads(line)
                except Exception as exc:
                    raise ValueError(f"Bad JSON at {path}:{num}") from exc


def load_chunks(path):
    chunks = []
    seen = set()
    for ch in read_jsonl(path):
        if not isinstance(ch.get("text"), str) or not ch.get("chunk_id"):
            continue
        if ch["chunk_id"] in seen:
            raise ValueError(f"Duplicate chunk_id: {ch['chunk_id']}")
        seen.add(ch["chunk_id"])
        chunks.append(ch)
    if not chunks:
        raise ValueError("No valid chunks found")
    return chunks


def load_questions(path, chunk_ids):
    out = []
    ids = set()
    for q in read_jsonl(path):
        if not q.get("id") or not q.get("question"):
            raise ValueError("Each question requires id and question")
        if q["id"] in ids:
            raise ValueError(f"Duplicate question id {q['id']}")
        ids.add(q["id"])
        gold = q.get("gold_chunk_ids", [])
        if not isinstance(gold, list):
            raise ValueError(f"Question {q['id']} gold_chunk_ids must be an array")
        if any(g not in chunk_ids for g in gold):
            print(f"WARN: {q['id']}: gold chunks not in corpus; scored as misses")
        out.append(q)
    if not out:
        raise ValueError("No labeled questions found")
    return out


def rrf(*rankings, k=60, limit=60):
    scores = defaultdict(float)
    for ranking in rankings:
        for pos, idx in enumerate(ranking, 1):
            scores[int(idx)] += 1.0 / (k + pos)
    return [idx for idx, _ in sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))[:limit]]


def scores_for(ranking, gold_ids, id_by_index):
    hits = [1 if id_by_index[i] in gold_ids else 0 for i in ranking]
    rank = next((pos for pos, hit in enumerate(hits, 1) if hit), None)
    return {
        "recall_at_5": sum(hits[:5]) / len(gold_ids),
        "recall_at_10": sum(hits[:10]) / len(gold_ids),
        "precision_at_5": sum(hits[:5]) / 5.0,
        "mrr_at_10": 1.0 / rank if rank and rank <= 10 else 0.0,
        "hit_at_5": float(any(hits[:5])),
    }


def setup_dense(texts, cache_dir, model_name, batch_size):
    import faiss
    import torch
    from sentence_transformers import SentenceTransformer

    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_file = cache_dir / "dense_embeddings.npy"
    print("Loading dense model:", model_name, flush=True)
    model = SentenceTransformer(model_name, device="cuda" if torch.cuda.is_available() else "cpu")
    if cache_file.exists():
        vec = np.load(cache_file, mmap_mode="r")
        if vec.shape[0] != len(texts):
            raise ValueError("Dense cache row count differs from chunks; delete cache_dir and retry")
        if vec.dtype != np.float32:
            raise ValueError("Dense cache must be float32")
        print("Reusing dense embeddings cache", vec.shape, flush=True)
    else:
        print(f"Encoding {len(texts)} passages (this can take a while)...", flush=True)
        vec = model.encode(texts, batch_size=batch_size, normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=True)
        vec = np.asarray(vec, dtype=np.float32)
        np.save(cache_file, vec)
    idx = faiss.IndexFlatIP(int(vec.shape[1]))
    idx.add(np.ascontiguousarray(vec, dtype=np.float32))
    return model, idx


def setup_bm25(texts):
    import bm25s
    print("Tokenizing and indexing BM25", flush=True)
    retriever = bm25s.BM25()
    corpus_tokens = bm25s.tokenize(texts, stopwords="en")
    retriever.index(corpus_tokens)
    del corpus_tokens
    return retriever, bm25s


def get_top_bm25(retriever, bm25s, query, n):
    tokenized = bm25s.tokenize([query], stopwords="en")
    indices, _ = retriever.retrieve(tokenized, k=n)
    return [int(i) for i in indices[0]]


def rerank_ids(reranker, question, candidates, texts, batch_size):
    if not candidates:
        return []
    pairs = [(question, texts[i][:4500]) for i in candidates]
    vals = reranker.compute_score(pairs, batch_size=batch_size, max_length=512)
    vals = np.atleast_1d(vals)
    if len(vals) != len(candidates):
        raise RuntimeError("Reranker score count mismatch")
    return [candidates[i] for i in np.argsort(-vals, kind="stable")]


def evaluate(args):
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    t0 = time.time()
    chunks = load_chunks(args.chunks)
    texts = [ch["text"] for ch in chunks]
    ids = [ch["chunk_id"] for ch in chunks]
    questions = load_questions(args.questions, set(ids))[:args.max_questions or None]
    print(f"Corpus: {len(chunks)} chunks, {len(set(ch.get('doc_name') for ch in chunks))} documents, {len(questions)} questions")
    args.out.mkdir(parents=True, exist_ok=True)
    args.cache.mkdir(parents=True, exist_ok=True)

    # Safety: cached corpus index is invalid if chunk IDs/order or model changes.
    import hashlib
    corpus_hash = hashlib.sha256((args.dense_model + "\n" + "\n".join(ids)).encode()).hexdigest()
    manifest = args.cache / "dense_cache_manifest.json"
    if manifest.exists():
        saved = json.loads(manifest.read_text(encoding="utf-8"))
        if saved.get("corpus_hash") != corpus_hash:
            raise ValueError("Dense cache belongs to a different model/chunk ordering. Delete cache folder and rerun")
    else:
        if (args.cache / "dense_embeddings.npy").exists():
            raise ValueError("Dense cache exists without manifest. Delete stale dense_embeddings.npy")
        manifest.write_text(json.dumps({"corpus_hash": corpus_hash, "dense_model": args.dense_model, "chunks": len(chunks)}, indent=2))

    model, dense_index = setup_dense(texts, args.cache, args.dense_model, args.embed_batch)
    bm25, bm25s = setup_bm25(texts)

    checkpoint_file = args.out / "predictions.jsonl"
    previous = {}
    if checkpoint_file.exists():
        for row in read_jsonl(checkpoint_file):
            previous[row["id"]] = row
    print(f"Resuming: {len(previous)} previously completed question(s)")

    # Batch all dense queries on GPU BEFORE loading reranker: avoids GPU OOM
    # and avoids repeatedly loading the dense model for every question.
    pending = [q for q in questions if str(q["id"]) not in previous]
    precomputed = {}
    if pending:
        query_vectors = model.encode(
            [q["question"] for q in pending],
            batch_size=args.embed_batch,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=True,
        )
        _, query_indices = dense_index.search(
            np.asarray(query_vectors, dtype=np.float32),
            min(args.candidates, dense_index.ntotal),
        )
        for q, dense_indices in zip(pending, query_indices):
            dense = [int(i) for i in dense_indices if i >= 0]
            lexical = get_top_bm25(bm25, bm25s, q["question"], args.candidates)
            precomputed[str(q["id"])] = (dense, lexical, rrf(dense, lexical, limit=args.candidates))

    del model
    import gc
    import torch
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    reranker = None
    for ix, q in enumerate(questions, 1):
        qid = str(q["id"])
        if qid in previous:
            continue
        start = time.time()
        question = q["question"]
        dense, lexical, hybrid = precomputed[qid]
        if reranker is None:
            from FlagEmbedding import FlagReranker
            print("Loading reranker:", args.rerank_model, flush=True)
            reranker = FlagReranker(args.rerank_model, use_fp16=torch.cuda.is_available())
        dense_rerank = rerank_ids(reranker, question, dense[:args.rerank_candidates], texts, args.rerank_batch)
        hybrid_rerank = rerank_ids(reranker, question, hybrid[:args.rerank_candidates], texts, args.rerank_batch)
        rankings = {
            "dense": dense, "bm25": lexical, "hybrid": hybrid,
            "dense_rerank": dense_rerank, "hybrid_rerank": hybrid_rerank,
        }
        gold = set(q["gold_chunk_ids"])
        row = {
            "id": qid, "question": question, "doc_name": q.get("doc_name"),
            "split": q.get("split"), "source": q.get("source"),
            "gold_status": q.get("gold_status", "unverified"),
            "gold_chunk_ids": list(gold),
            "metrics": {mode: scores_for(ranks, gold, ids) if gold else None for mode, ranks in rankings.items()},
            "ranked_chunk_ids": {mode: [ids[j] for j in ranks[:10]] for mode, ranks in rankings.items()},
            "elapsed_seconds": round(time.time() - start, 3),
        }
        with checkpoint_file.open("a", encoding="utf-8") as out:
            out.write(json.dumps(row, ensure_ascii=False) + "\n")
        previous[qid] = row
        print(f"[{ix}/{len(questions)}] {qid}: {row['elapsed_seconds']:.1f}s", flush=True)

    rows = [previous[str(q["id"])] for q in questions if str(q["id"]) in previous]
    summary = {
        "corpus_chunks": len(chunks),
        "corpus_documents": len(set(ch.get("doc_name") for ch in chunks)),
        "questions": len(rows),
        "questions_with_gold_chunks": sum(bool(r["gold_chunk_ids"]) for r in rows),
        "questions_without_gold_chunks": sum(not r["gold_chunk_ids"] for r in rows),
        "questions_by_gold_status": dict(__import__("collections").Counter(r.get("gold_status") for r in rows)),
        "runtime_seconds_including_index_setup": round(time.time() - t0, 2),
        "model": args.dense_model,
        "reranker": args.rerank_model,
        "candidates": args.candidates,
        "rerank_candidates": args.rerank_candidates,
        "rrf_k": 60,
        "metrics": {},
    }
    for mode in MODES:
        summary["metrics"][mode] = {
            key: round(float(np.mean([r["metrics"][mode][key] for r in rows if r["metrics"][mode] is not None])), 4)
            for key in ("recall_at_5", "recall_at_10", "precision_at_5", "mrr_at_10", "hit_at_5")
        }
    summary["metrics_by_cohort"] = {}
    for cohort, subset in {
        "financebench_aligned": [r for r in rows if r["source"] == "FinanceBench_official" and r["gold_status"] == "aligned_evidence"],
        "auto_anchored_proxy": [r for r in rows if r["gold_status"] == "auto_anchored_retrieval_proxy_requires_review"],
    }.items():
        summary["metrics_by_cohort"][cohort] = {
            "questions": len(subset),
            "metrics": {
                mode: {
                    key: round(float(np.mean([r["metrics"][mode][key] for r in subset])), 4) if subset else None
                    for key in ("recall_at_5", "recall_at_10", "precision_at_5", "mrr_at_10", "hit_at_5")
                } for mode in MODES
            }
        }
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    with (args.out / "summary.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["mode", "recall_at_5", "recall_at_10", "precision_at_5", "mrr_at_10", "hit_at_5"])
        writer.writeheader()
        for mode, vals in summary["metrics"].items():
            writer.writerow({"mode": mode, **vals})
    print(json.dumps(summary, indent=2))
    print("RESULTS:", args.out)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--chunks", type=Path, required=True)
    p.add_argument("--questions", type=Path, required=True)
    p.add_argument("--out", type=Path, default=Path("/kaggle/working/results"))
    p.add_argument("--cache", type=Path, default=Path("/kaggle/working/cache"))
    p.add_argument("--dense-model", default="BAAI/bge-m3")
    p.add_argument("--rerank-model", default="BAAI/bge-reranker-v2-m3")
    p.add_argument("--embed-batch", type=int, default=16)
    p.add_argument("--rerank-batch", type=int, default=8)
    p.add_argument("--candidates", type=int, default=50)
    p.add_argument("--rerank-candidates", type=int, default=30)
    p.add_argument("--max-questions", type=int, default=0)
    evaluate(p.parse_args())
