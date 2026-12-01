#!/usr/bin/env python3
"""
Step 6: Build Portable Hybrid Dense (BAAI/bge-m3) + Lexical (BM25Okapi + RRF) Index
over all refined chunks in data/processed/rag_chunks.jsonl -> data/index/.

Outputs under data/index/:
  - bge_m3_embeddings.npy      (float32, L2-normalized, shape [N, 1024])
  - bm25_tokens.json           (tokenized corpus for deterministic BM25Okapi rebuild)
  - chunks_index.jsonl         (aligned chunk metadata + text)
  - index_manifest.json        (model, dimensions, counts, build time)
  - retrieval_smoke_test.json  (Top-5 Hybrid RRF verification on 5 diverse queries)
"""

from __future__ import annotations

import json
from pathlib import Path
import re
import time
from typing import Any

import numpy as np
from rank_bm25 import BM25Okapi
import torch
from transformers import AutoModel, AutoTokenizer

ROOT_DIR = Path(__file__).resolve().parent.parent
CHUNKS_PATH = ROOT_DIR / "data" / "processed" / "rag_chunks.jsonl"
MODEL_DIR = ROOT_DIR / "models" / "bge-m3"
INDEX_DIR = ROOT_DIR / "data" / "index"

MAX_LENGTH = 1024
BATCH_SIZE = 16
RRF_K = 60

TOKEN_RE = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*", re.I)


def tokenize_legal(text: str) -> list[str]:
    """Lowercase tokenizer preserving hyphenated legal/form codes (e.g., pdl-spp, a18-b, c-spp)."""
    return TOKEN_RE.findall(text.lower())


def load_chunks() -> list[dict[str, Any]]:
    chunks: list[dict[str, Any]] = []
    with CHUNKS_PATH.open("r", encoding="utf-8") as f:
        for ln in f:
            ln = ln.strip()
            if ln:
                chunks.append(json.loads(ln))
    return chunks


def encode_texts(
    texts: list[str],
    tokenizer: AutoTokenizer,
    model: AutoModel,
    device: str,
    batch_size: int = BATCH_SIZE,
    max_length: int = MAX_LENGTH,
) -> np.ndarray:
    all_embs: list[np.ndarray] = []
    total = len(texts)
    t0 = time.time()
    for start in range(0, total, batch_size):
        batch = texts[start : start + batch_size]
        enc = tokenizer(
            batch,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        ).to(device)
        with torch.no_grad():
            out = model(**enc)
            # BGE-M3 uses CLS pooling (per 1_Pooling/config.json) + L2 normalization
            cls_emb = out.last_hidden_state[:, 0]
            cls_emb = torch.nn.functional.normalize(cls_emb, p=2, dim=-1)
        all_embs.append(cls_emb.cpu().numpy().astype(np.float32))
        done = min(start + batch_size, total)
        if done % 64 == 0 or done == total:
            print(f"  Embedded {done}/{total} chunks ({time.time() - t0:.1f}s)", flush=True)
    return np.vstack(all_embs)


def hybrid_search(
    query: str,
    embeddings: np.ndarray,
    bm25: BM25Okapi,
    chunks: list[dict[str, Any]],
    tokenizer: AutoTokenizer,
    model: AutoModel,
    device: str,
    top_k: int = 5,
    candidate_k: int = 20,
) -> list[dict[str, Any]]:
    q_emb = encode_texts([query], tokenizer, model, device, batch_size=1, max_length=512)[0]
    dense_scores = embeddings @ q_emb
    dense_top = np.argsort(-dense_scores)[:candidate_k]

    q_toks = tokenize_legal(query)
    bm25_scores = bm25.get_scores(q_toks)
    bm25_top = np.argsort(-bm25_scores)[:candidate_k]

    rrf_scores: dict[int, float] = {}
    for rank, idx in enumerate(dense_top, start=1):
        rrf_scores[int(idx)] = rrf_scores.get(int(idx), 0.0) + 1.0 / (RRF_K + rank)
    for rank, idx in enumerate(bm25_top, start=1):
        rrf_scores[int(idx)] = rrf_scores.get(int(idx), 0.0) + 1.0 / (RRF_K + rank)

    ranked = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)[:top_k]
    results = []
    for idx, rrf in ranked:
        ch = chunks[idx]
        results.append({
            "chunk_id": ch["chunk_id"],
            "section_key": ch["section_key"],
            "source_file": ch["source_file"],
            "article": ch["article"],
            "section": ch["section"],
            "page_range": ch["page_range"],
            "rrf_score": round(float(rrf), 5),
            "dense_score": round(float(dense_scores[idx]), 4),
            "bm25_score": round(float(bm25_scores[idx]), 4),
            "preview": ch["text"][:160].replace("\n", " "),
        })
    return results


def main() -> None:
    INDEX_DIR.mkdir(parents=True, exist_ok=True)
    chunks = load_chunks()
    print(f"Loaded {len(chunks)} chunks from {CHUNKS_PATH}", flush=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cpu":
        torch.set_num_threads(8)
    print(f"Loading local BAAI/bge-m3 from {MODEL_DIR} on device={device} ...", flush=True)

    t0 = time.time()
    tokenizer = AutoTokenizer.from_pretrained(str(MODEL_DIR), local_files_only=True)
    model = AutoModel.from_pretrained(str(MODEL_DIR), local_files_only=True).to(device)
    model.eval()

    # Build enriched text for embedding (prepends source/article/section context for stronger retrieval)
    embed_inputs = [
        f"{c['law_or_resolution']} | {c['article']} | {c['section']}\n{c['text']}"
        for c in chunks
    ]
    embeddings = encode_texts(embed_inputs, tokenizer, model, device)
    emb_path = INDEX_DIR / "bge_m3_embeddings.npy"
    np.save(str(emb_path), embeddings)

    # Build BM25 lexical index
    tokenized_corpus = [tokenize_legal(t) for t in embed_inputs]
    bm25 = BM25Okapi(tokenized_corpus)
    (INDEX_DIR / "bm25_tokens.json").write_text(json.dumps(tokenized_corpus), encoding="utf-8")

    # Save aligned chunk records
    with (INDEX_DIR / "chunks_index.jsonl").open("w", encoding="utf-8") as f:
        for c in chunks:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")

    elapsed = time.time() - t0
    manifest = {
        "embedding_model": "BAAI/bge-m3",
        "local_model_dir": "models/bge-m3",
        "device_used": device,
        "num_chunks": len(chunks),
        "embedding_dim": int(embeddings.shape[1]),
        "max_length_tokens": MAX_LENGTH,
        "pooling": "cls",
        "normalized": True,
        "lexical_index": "BM25Okapi",
        "fusion": f"RRF(k={RRF_K})",
        "default_top_k": 5,
        "build_seconds": round(elapsed, 2),
    }
    (INDEX_DIR / "index_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Saved hybrid index to {INDEX_DIR} in {elapsed:.1f}s (shape={embeddings.shape})", flush=True)

    # 5-query retrieval smoke test (Top-K = 5)
    smoke_queries = [
        "What are the qualifications of official watchers under COMELEC Resolution No. 11076?",
        "What is CEF No. A35 and how many copies are prepared?",
        "What is the maximum airtime limit for national candidates under the Fair Election Act IRR?",
        "Ano ang Gawad ng Kapahintulutan o Pagpapaubaya para sa PPP voters?",
        "Who may exercise suffrage under Article V of the 1987 Philippine Constitution?",
    ]
    smoke_out = []
    print("\n=== TOP-5 HYBRID RRF SMOKE TEST ===", flush=True)
    for q in smoke_queries:
        hits = hybrid_search(q, embeddings, bm25, chunks, tokenizer, model, device, top_k=5)
        smoke_out.append({"query": q, "top_5": hits})
        print(f"\nQ: {q}")
        for rank, h in enumerate(hits, start=1):
            print(f"  #{rank} [{h['rrf_score']:.4f} | dense={h['dense_score']:.3f} bm25={h['bm25_score']:.1f}] {h['chunk_id']} ({h['section']})")

    (INDEX_DIR / "retrieval_smoke_test.json").write_text(
        json.dumps(smoke_out, indent=2, ensure_ascii=False), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
