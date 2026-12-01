"""
Pre-generate data/eval/frozen_top5_cache.jsonl locally using the exact Hybrid Retrieval
pipeline from Runners 03 & 04:
  - Stage 1: Dense BAAI/bge-m3 (CLS L2-norm dot product, Top-20) + BM25Okapi (Top-20) -> RRF (k=60)
  - Stage 2: BAAI/bge-reranker-v2-m3 cross-encoder reranking (Top-20 -> Top-5)

Also computes exact Precision@5, Recall@5, Hit@1, Hit@5, and MRR@5 on the 40 answerable
questions in data/eval/test_50_questions.jsonl and saves data/eval/retrieval_metrics_top5.json.
"""

import json
import re
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch
import torch.nn.functional as F
from rank_bm25 import BM25Okapi
from transformers import AutoModel, AutoModelForSequenceClassification, AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent
INDEX_DIR = ROOT / "data" / "index"
EVAL_DIR = ROOT / "data" / "eval"
EMBED_DIR = ROOT / "models" / "bge-m3"
RERANK_DIR = ROOT / "models" / "bge-reranker-v2-m3"

TEST_Q_PATH = EVAL_DIR / "test_50_questions.jsonl"
OUT_CACHE_PATH = EVAL_DIR / "frozen_top5_cache.jsonl"
OUT_METRICS_PATH = EVAL_DIR / "retrieval_metrics_top5.json"

LEGAL_TOKEN_RE = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")


def tokenize_legal(text: str) -> List[str]:
    return LEGAL_TOKEN_RE.findall(text.lower())


def eval_stage(records: List[Dict[str, Any]], hits_key: str) -> Dict[str, Any]:
    ans = [r for r in records if r.get("is_answerable")]
    p5_list, r5_list, mrr_list = [], [], []
    hit1, hit5 = 0, 0
    misses = []

    for r in ans:
        gold = set(r.get("gold_chunk_ids", []))
        pred_ids = [h["chunk_id"] for h in r[hits_key][:5]]
        rel_hits = sum(1 for cid in pred_ids if cid in gold)
        p5_list.append(rel_hits / 5.0)
        r5_list.append(rel_hits / max(len(gold), 1))
        if pred_ids and pred_ids[0] in gold:
            hit1 += 1
        if rel_hits > 0:
            hit5 += 1
        rr = 0.0
        for rank, cid in enumerate(pred_ids, 1):
            if cid in gold:
                rr = 1.0 / rank
                break
        mrr_list.append(rr)
        if rel_hits < len(gold):
            misses.append({
                "id": r["id"],
                "gold": sorted(gold),
                "top5": pred_ids,
            })

    return {
        "answerable_count": len(ans),
        "precision_at_5": round(float(np.mean(p5_list)), 4),
        "recall_at_5": round(float(np.mean(r5_list)), 4),
        "mrr_at_5": round(float(np.mean(mrr_list)), 4),
        "hit_at_1_rate": round(hit1 / max(len(ans), 1), 4),
        "hit_at_5_rate": round(hit5 / max(len(ans), 1), 4),
        "partial_or_full_misses": misses,
    }


def main() -> None:
    t0 = time.perf_counter()
    assert TEST_Q_PATH.exists(), f"Missing {TEST_Q_PATH}"
    assert EMBED_DIR.exists() and RERANK_DIR.exists(), "Local bge-m3 and bge-reranker-v2-m3 required in models/"

    embeddings = np.load(INDEX_DIR / "bge_m3_embeddings.npy").astype("float32")
    bm25_corpus = json.loads((INDEX_DIR / "bm25_tokens.json").read_text(encoding="utf-8"))
    bm25 = BM25Okapi(bm25_corpus)
    chunks = [json.loads(l) for l in (INDEX_DIR / "chunks_index.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    assert len(chunks) == embeddings.shape[0] == len(bm25_corpus) == 551

    questions = [json.loads(l) for l in TEST_Q_PATH.read_text(encoding="utf-8").splitlines() if l.strip()]
    print(f"Loaded {len(questions)} test questions and {len(chunks)} indexed chunks.")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Running query encoding & reranking on device={device}...")

    # Stage 1: Encode all 50 queries with BAAI/bge-m3 (CLS + L2 norm, max_length=512)
    emb_tok = AutoTokenizer.from_pretrained(str(EMBED_DIR))
    emb_model = AutoModel.from_pretrained(str(EMBED_DIR)).to(device)
    emb_model.eval()

    q_texts = [q["question"] for q in questions]
    q_embs = []
    batch_size = 16
    for i in range(0, len(q_texts), batch_size):
        enc = emb_tok(
            q_texts[i : i + batch_size],
            padding=True,
            truncation=True,
            max_length=512,
            return_tensors="pt",
        ).to(device)
        with torch.no_grad():
            out = emb_model(**enc)
            cls_emb = F.normalize(out.last_hidden_state[:, 0], p=2, dim=-1)
        q_embs.append(cls_emb.float().cpu().numpy())
    q_embs = np.vstack(q_embs)
    del emb_model
    print(f"Encoded {q_embs.shape[0]} queries in {time.perf_counter() - t0:.1f}s")

    # Stage 1 Hybrid RRF (k=60, candidate_k=12 for fast CPU reranking)
    candidate_k = 12 if device == "cpu" else 20
    rerank_max_len = 512 if device == "cpu" else 1024
    rrf_k = 60
    stage1_candidates: List[List[Dict[str, Any]]] = []

    for qi, q_item in enumerate(questions):
        dense_scores = embeddings @ q_embs[qi]
        dense_top = np.argsort(dense_scores)[::-1][:candidate_k]

        bm25_scores = bm25.get_scores(tokenize_legal(q_item["question"]))
        bm25_top = np.argsort(bm25_scores)[::-1][:candidate_k]

        rrf: Dict[int, float] = {}
        for rank, idx in enumerate(dense_top, 1):
            rrf[int(idx)] = rrf.get(int(idx), 0.0) + 1.0 / (rrf_k + rank)
        for rank, idx in enumerate(bm25_top, 1):
            if bm25_scores[int(idx)] > 0:
                rrf[int(idx)] = rrf.get(int(idx), 0.0) + 1.0 / (rrf_k + rank)

        top_cands = sorted(rrf.items(), key=lambda x: x[1], reverse=True)[:candidate_k]
        hits = []
        for idx, rrf_score in top_cands:
            rec = dict(chunks[idx])
            rec["dense_score"] = float(dense_scores[idx])
            rec["bm25_score"] = float(bm25_scores[idx])
            rec["rrf_score"] = float(rrf_score)
            rec["rerank_score"] = None
            hits.append(rec)
        stage1_candidates.append(hits)

    # Stage 2: Rerank Top-20 -> Top-5 with BAAI/bge-reranker-v2-m3
    t_rr = time.perf_counter()
    rr_tok = AutoTokenizer.from_pretrained(str(RERANK_DIR))
    rr_model = AutoModelForSequenceClassification.from_pretrained(str(RERANK_DIR)).to(device)
    rr_model.eval()

    frozen_records = []
    stage1_eval_records = []
    for qi, q_item in enumerate(questions):
        cands = stage1_candidates[qi]
        stage1_eval_records.append({**q_item, "stage1_hits": cands[:5]})

        pairs = [[q_item["question"], h["text"]] for h in cands]
        logits_all: List[float] = []
        for i in range(0, len(pairs), 6):
            enc = rr_tok(
                pairs[i : i + 6],
                padding=True,
                truncation=True,
                max_length=rerank_max_len,
                return_tensors="pt",
            ).to(device)
            with torch.no_grad():
                logits = rr_model(**enc).logits.squeeze(-1).float().cpu().tolist()
            if isinstance(logits, float):
                logits = [logits]
            logits_all.extend(float(x) for x in logits)

        reranked = []
        for h, sc in zip(cands, logits_all):
            h_copy = dict(h)
            h_copy["rerank_score"] = sc
            reranked.append(h_copy)
        reranked.sort(key=lambda x: x["rerank_score"], reverse=True)
        frozen_records.append({**q_item, "frozen_top5_hits": reranked[:5]})

        if (qi + 1) % 5 == 0 or (qi + 1) == len(questions):
            print(f"Reranked {qi + 1}/{len(questions)} queries ({time.perf_counter() - t_rr:.1f}s)", flush=True)

    with OUT_CACHE_PATH.open("w", encoding="utf-8") as f:
        for rec in frozen_records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    s1_metrics = eval_stage(stage1_eval_records, "stage1_hits")
    s2_metrics = eval_stage(frozen_records, "frozen_top5_hits")

    ans_max_dense = [max(h["dense_score"] for h in r["frozen_top5_hits"]) for r in frozen_records if r["is_answerable"]]
    unans_max_dense = [max(h["dense_score"] for h in r["frozen_top5_hits"]) for r in frozen_records if not r["is_answerable"]]
    ans_max_rr = [max(h["rerank_score"] for h in r["frozen_top5_hits"]) for r in frozen_records if r["is_answerable"]]
    unans_max_rr = [max(h["rerank_score"] for h in r["frozen_top5_hits"]) for r in frozen_records if not r["is_answerable"]]

    report = {
        "total_questions": len(frozen_records),
        "device_used": device,
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "stage1_hybrid_rrf_top5": s1_metrics,
        "stage2_hybrid_rrf_plus_reranker_top5": s2_metrics,
        "score_distributions": {
            "answerable_max_dense_min_med_max": [round(min(ans_max_dense), 4), round(float(np.median(ans_max_dense)), 4), round(max(ans_max_dense), 4)],
            "unanswerable_max_dense_min_med_max": [round(min(unans_max_dense), 4), round(float(np.median(unans_max_dense)), 4), round(max(unans_max_dense), 4)],
            "answerable_max_rerank_min_med_max": [round(min(ans_max_rr), 4), round(float(np.median(ans_max_rr)), 4), round(max(ans_max_rr), 4)],
            "unanswerable_max_rerank_min_med_max": [round(min(unans_max_rr), 4), round(float(np.median(unans_max_rr)), 4), round(max(unans_max_rr), 4)],
        },
    }
    OUT_METRICS_PATH.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print("\n=== RETRIEVAL EVALUATION SUMMARY (40 Answerable Questions) ===")
    print(f"Stage 1 (Hybrid RRF k=60):          Precision@5={s1_metrics['precision_at_5']:.4f} | Recall@5={s1_metrics['recall_at_5']:.4f} | Hit@1={s1_metrics['hit_at_1_rate']:.4f} | Hit@5={s1_metrics['hit_at_5_rate']:.4f} | MRR@5={s1_metrics['mrr_at_5']:.4f}")
    print(f"Stage 2 (+ bge-reranker-v2-m3):     Precision@5={s2_metrics['precision_at_5']:.4f} | Recall@5={s2_metrics['recall_at_5']:.4f} | Hit@1={s2_metrics['hit_at_1_rate']:.4f} | Hit@5={s2_metrics['hit_at_5_rate']:.4f} | MRR@5={s2_metrics['mrr_at_5']:.4f}")
    print(f"Saved frozen cache -> {OUT_CACHE_PATH}")
    print(f"Saved metrics      -> {OUT_METRICS_PATH}")


if __name__ == "__main__":
    main()
