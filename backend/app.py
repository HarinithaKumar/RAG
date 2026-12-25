"""
FastAPI backend for the IndicQA Language-Aware Hybrid RAG pipeline.
Reproduces the Kaggle notebook's exact inference pipeline:
1. TF-IDF (char_wb 1-4) + LogisticRegression language filtering
2. Sparse BM25Okapi retrieval (top-30)
3. Dense intfloat/multilingual-e5-base retrieval (top-30)
4. Reciprocal Rank Fusion (k_rrf = 60)
5. BAAI/bge-reranker-v2-m3 cross-encoder reranking
6. Fine-tuned reader_large_ft (XLM-RoBERTa Large) extractive QA + rank-weighted selection
"""

import gc
import json
import logging
import os
import pickle
import re
import time
import unicodedata
from pathlib import Path
from typing import List, Optional

import numpy as np
import torch
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder, SentenceTransformer
from transformers import AutoModelForQuestionAnswering, AutoTokenizer

BASE_DIR = Path(__file__).resolve().parent
READER_DIR = Path(os.environ.get("READER_MODEL_DIR", str(BASE_DIR / "reader_large_ft")))
DATA_DIR = Path(os.environ.get("INDICQA_DATA_DIR", str(BASE_DIR / "data")))
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
BGE_QUANTIZE_INT8 = os.environ.get("BGE_QUANTIZE_INT8", "false").lower() == "true"
BGE_BATCH_SIZE = max(1, int(os.environ.get("BGE_BATCH_SIZE", "4")))

logger = logging.getLogger("indicqa.backend")
if not logger.handlers:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(name)s: %(message)s")

app = FastAPI(title="IndicQA Hybrid RAG API", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:8000",
        "http://127.0.0.1:8000",
        "*",
    ],
    allow_methods=["*"],
    allow_headers=["*"],
)


class AskRequest(BaseModel):
    question: str
    language: str = "auto"
    custom_context: Optional[str] = None
    retrieval_mode: str = Field(default="hybrid", pattern="^(hybrid|dense|bm25)$")
    rerank: bool = True
    language_filter: bool = True
    k_read: int = Field(default=2, ge=1, le=5)
    alpha: float = Field(default=3.0, ge=0.0, le=10.0)


class PipelineState:
    tok = None
    reader = None
    dense_enc = None
    reranker = None
    bm25 = None
    passages: List[str] = []
    passage_langs: Optional[np.ndarray] = None
    passage_emb: Optional[np.ndarray] = None
    lang_vec = None
    lang_clf = None
    bge_mode: str = "unloaded"
    startup_errors: List[str] = []


state = PipelineState()


def tokenize_bm25(s: str) -> List[str]:
    return re.findall(r"\w+", s.lower())


def script_id_fallback(s: str) -> str:
    for ch in s:
        if ch.isalpha():
            try:
                name = unicodedata.name(ch).split()[0]
                mapping = {
                    "DEVANAGARI": "hi",
                    "BENGALI": "bn",
                    "TAMIL": "ta",
                    "TELUGU": "te",
                    "GUJARATI": "gu",
                    "KANNADA": "kn",
                    "MALAYALAM": "ml",
                    "ORIYA": "or",
                    "GURMUKHI": "pa",
                }
                if name in mapping:
                    return mapping[name]
            except ValueError:
                continue
    return "hi"


def predict_language(question: str) -> str:
    if state.lang_vec is not None and state.lang_clf is not None:
        return str(state.lang_clf.predict(state.lang_vec.transform([question]))[0])
    return script_id_fallback(question)


@torch.no_grad()
def read_passage(
    question: str, passage: str, max_len: int = 384, stride: int = 128, max_ans: int = 30
):
    """Exact sliding-window extractive span scoring from the Kaggle notebook."""
    batch = state.tok(
        [question],
        [passage],
        truncation="only_second",
        max_length=max_len,
        stride=stride,
        return_overflowing_tokens=True,
        return_offsets_mapping=True,
        padding="max_length",
        return_tensors="pt",
    )
    offs = batch["offset_mapping"]
    ids = batch["input_ids"]
    att = batch["attention_mask"]
    seqm = torch.tensor(
        [[1 if x == 1 else 0 for x in batch.sequence_ids(b)] for b in range(len(ids))]
    )

    idx = torch.arange(max_len, device=DEVICE)
    band = (idx[None, :] >= idx[:, None]) & (idx[None, :] - idx[:, None] < max_ans)

    best_score, best_span = -1.0, ""
    for i in range(len(ids)):
        with torch.autocast("cuda", dtype=torch.float16, enabled=(DEVICE == "cuda")):
            out = state.reader(
                input_ids=ids[i : i + 1].to(DEVICE),
                attention_mask=att[i : i + 1].to(DEVICE),
            )
        m = seqm[i : i + 1].to(DEVICE).bool()
        sl = out.start_logits.float().masked_fill(~m, -1e4).softmax(-1)
        el = out.end_logits.float().masked_fill(~m, -1e4).softmax(-1)
        sc = (sl[:, :, None] * el[:, None, :]).masked_fill(~band, 0)
        val, flat = sc.view(1, -1).max(-1)
        score = float(val[0].item())
        if score > best_score:
            f_idx = int(flat[0].item())
            si, ei = f_idx // max_len, f_idx % max_len
            a = int(offs[i][si][0].item())
            b = int(offs[i][ei][1].item())
            if b > a:
                best_score = score
                best_span = passage[a:b]

    return max(best_score, 0.0), best_span


@app.on_event("startup")
def startup_event():
    state.startup_errors = []

    if not (READER_DIR / "config.json").exists():
        state.startup_errors.append(
            f"Fine-tuned reader checkpoint not found at {READER_DIR}."
        )
    else:
        state.tok = AutoTokenizer.from_pretrained(str(READER_DIR))
        state.reader = (
            AutoModelForQuestionAnswering.from_pretrained(str(READER_DIR))
            .to(DEVICE)
            .eval()
        )

    corpus_path = DATA_DIR / "corpus.json"
    emb_path = DATA_DIR / "passage_emb.npy"
    clf_path = DATA_DIR / "lang_clf.pkl"

    if not corpus_path.exists() or not emb_path.exists():
        state.startup_errors.append(
            f"Prepared IndicQA corpus not found in {DATA_DIR}. Run 'python prepare_data.py' first."
        )
        return

    with open(corpus_path, "r", encoding="utf-8") as f:
        corpus_data = json.load(f)
    state.passages = corpus_data["passages"]
    state.passage_langs = np.array(corpus_data["langs"])
    state.passage_emb = np.load(emb_path)
    state.bm25 = BM25Okapi([tokenize_bm25(p) for p in state.passages])

    if clf_path.exists():
        with open(clf_path, "rb") as f:
            clf_data = pickle.load(f)
        state.lang_vec = clf_data["vec"]
        state.lang_clf = clf_data["clf"]

    state.dense_enc = SentenceTransformer("intfloat/multilingual-e5-base", device=DEVICE)
    rerank_kwargs = {"torch_dtype": torch.float16} if DEVICE == "cuda" else {}
    state.reranker = CrossEncoder(
        "BAAI/bge-reranker-v2-m3",
        max_length=512,
        device=DEVICE,
        model_kwargs=rerank_kwargs,
    )
    if DEVICE == "cuda":
        state.bge_mode = "fp16_cuda"
        logger.info("BGE reranker loaded: original FP16 on CUDA.")
    elif BGE_QUANTIZE_INT8:
        try:
            logger.info(
                "Applying experimental CPU INT8 dynamic quantization to BGE reranker Linear layers..."
            )
            state.reranker.model.eval()
            torch.ao.quantization.quantize_dynamic(
                state.reranker.model,
                {torch.nn.Linear},
                dtype=torch.qint8,
                inplace=True,
            )
            gc.collect()
            state.bge_mode = "int8_dynamic_cpu"
            logger.info("BGE reranker active mode: QUANTIZED (CPU INT8 dynamic, Linear layers).")
        except Exception as exc:
            logger.warning(
                "CPU INT8 dynamic quantization failed for BGE reranker (%s); falling back to original FP32 model.",
                exc,
            )
            del state.reranker
            gc.collect()
            state.reranker = CrossEncoder(
                "BAAI/bge-reranker-v2-m3",
                max_length=512,
                device=DEVICE,
                model_kwargs={},
            )
            state.bge_mode = "fp32_cpu"
            logger.info("BGE reranker active mode: ORIGINAL (FP32 CPU fallback).")
    else:
        state.bge_mode = "fp32_cpu"
        logger.info(
            "BGE reranker active mode: ORIGINAL (FP32 CPU). Set BGE_QUANTIZE_INT8=true to enable experimental INT8 dynamic quantization."
        )


@app.get("/api/health")
def health():
    return {
        "status": "ok" if not state.startup_errors else "degraded",
        "device": DEVICE,
        "reader_model": str(READER_DIR) if state.reader is not None else None,
        "corpus_size": len(state.passages),
        "retrievers_loaded": state.dense_enc is not None and state.reranker is not None,
        "bge_mode": state.bge_mode,
        "bge_batch_size": BGE_BATCH_SIZE,
        "errors": state.startup_errors,
    }


@app.post("/api/ask")
def ask(req: AskRequest):
    t_total_start = time.perf_counter()

    if state.reader is None or state.tok is None:
        raise HTTPException(
            status_code=503,
            detail=f"Reader model not loaded. Expected checkpoint at {READER_DIR}.",
        )

    t_lang_start = time.perf_counter()
    pred_lang = req.language if req.language != "auto" else predict_language(req.question)
    language_detection_ms = round((time.perf_counter() - t_lang_start) * 1000, 2)

    if req.custom_context:
        t_reader_start = time.perf_counter()
        score, span = read_passage(req.question, req.custom_context)
        xlmr_reader_ms = round((time.perf_counter() - t_reader_start) * 1000, 2)
        total_ms = round((time.perf_counter() - t_total_start) * 1000, 2)
        return {
            "predicted_language": pred_lang,
            "answer": span,
            "final_score": score,
            "reader_score": score,
            "selected_rank": 1,
            "passages": [
                {
                    "rank": 1,
                    "passage_id": "custom",
                    "text": req.custom_context,
                    "answer_span": span,
                    "reader_score": score,
                    "bge_score": None,
                    "final_score": score,
                    "selected": True,
                }
            ],
            "trace": [
                {"title": "1. Language ID", "detail": f"Predicted: {pred_lang}", "status": "done"},
                {"title": "2. First-Stage Retrieval", "detail": "Bypassed (custom)", "status": "skipped"},
                {"title": "3. RRF Fusion", "detail": "Bypassed", "status": "skipped"},
                {"title": "4. BGE Reranker", "detail": "Bypassed", "status": "skipped"},
                {"title": "5. XLM-R Large Reader", "detail": "Direct context read", "status": "done"},
                {"title": "6. Rank Selection", "detail": "Single passage", "status": "done"},
            ],
            "stage_timings_ms": {
                "language_detection_ms": language_detection_ms,
                "bm25_retrieval_ms": 0.0,
                "dense_retrieval_ms": 0.0,
                "rrf_fusion_ms": 0.0,
                "bge_reranking_ms": 0.0,
                "xlmr_reader_ms": xlmr_reader_ms,
                "total_ms": total_ms,
            },
            "total_ms": total_ms,
        }

    if not state.passages or state.passage_emb is None or state.bm25 is None:
        raise HTTPException(
            status_code=503,
            detail=f"IndicQA corpus not loaded from {DATA_DIR}. Run 'python prepare_data.py' first.",
        )

    n = len(state.passages)
    if req.language_filter:
        allow = state.passage_langs == pred_lang
        if not allow.any():
            allow = np.ones(n, dtype=bool)
    else:
        allow = np.ones(n, dtype=bool)

    topn = 30
    rankings = []

    bm25_retrieval_ms = 0.0
    if req.retrieval_mode in ("bm25", "hybrid"):
        t_bm25_start = time.perf_counter()
        s = np.where(allow, state.bm25.get_scores(tokenize_bm25(req.question)), -1e9)
        idx = np.argsort(-s)[:topn]
        rankings.append(idx[allow[idx]])
        bm25_retrieval_ms = round((time.perf_counter() - t_bm25_start) * 1000, 2)

    dense_retrieval_ms = 0.0
    if req.retrieval_mode in ("dense", "hybrid"):
        t_dense_start = time.perf_counter()
        q_emb = state.dense_enc.encode(
            ["query: " + req.question], normalize_embeddings=True, show_progress_bar=False
        )
        dense_scores = (q_emb @ state.passage_emb.T)[0]
        s = np.where(allow, dense_scores, -1e9)
        idx = np.argsort(-s)[:topn]
        rankings.append(idx[allow[idx]])
        dense_retrieval_ms = round((time.perf_counter() - t_dense_start) * 1000, 2)

    t_rrf_start = time.perf_counter()
    rrf = {}
    for r_list in rankings:
        for rank, idx in enumerate(r_list):
            rrf[int(idx)] = rrf.get(int(idx), 0.0) + 1.0 / (60 + rank + 1)

    cands = [i for i, _ in sorted(rrf.items(), key=lambda x: -x[1])][:topn]
    bge_scores = [None] * len(cands)
    rrf_fusion_ms = round((time.perf_counter() - t_rrf_start) * 1000, 2)

    bge_reranking_ms = 0.0
    if req.rerank and state.reranker is not None and cands:
        t_rerank_start = time.perf_counter()
        pairs = [(req.question, state.passages[i]) for i in cands]
        with torch.inference_mode():
            sc = state.reranker.predict(
                pairs, batch_size=BGE_BATCH_SIZE, show_progress_bar=False
            )
        order = np.argsort(-np.array(sc))
        cands = [cands[j] for j in order]
        bge_scores = [float(sc[j]) for j in order]
        bge_reranking_ms = round((time.perf_counter() - t_rerank_start) * 1000, 2)

    t_reader_start = time.perf_counter()
    top_k = cands[: req.k_read]
    passage_results = []
    best_final, best_idx = -1.0, 0

    for rank_idx, pid in enumerate(top_k):
        r = rank_idx + 1
        r_score, span = read_passage(req.question, state.passages[pid])
        f_score = r_score / (1.0 + req.alpha * (r - 1))
        if f_score > best_final:
            best_final = f_score
            best_idx = rank_idx
        passage_results.append(
            {
                "rank": r,
                "passage_id": pid,
                "text": state.passages[pid],
                "answer_span": span,
                "reader_score": r_score,
                "bge_score": bge_scores[rank_idx],
                "final_score": f_score,
                "selected": False,
            }
        )
    xlmr_reader_ms = round((time.perf_counter() - t_reader_start) * 1000, 2)

    if passage_results:
        passage_results[best_idx]["selected"] = True
        winner = passage_results[best_idx]
    else:
        winner = {"answer_span": "", "final_score": 0.0, "reader_score": 0.0, "rank": 1}

    total_ms = round((time.perf_counter() - t_total_start) * 1000, 2)

    return {
        "predicted_language": pred_lang,
        "answer": winner["answer_span"],
        "final_score": winner["final_score"],
        "reader_score": winner["reader_score"],
        "selected_rank": winner["rank"],
        "passages": passage_results,
        "trace": [
            {"title": "1. Language ID", "detail": f"Predicted: {pred_lang}", "status": "done" if req.language_filter else "skipped"},
            {"title": "2. First-Stage Retrieval", "detail": f"Mode: {req.retrieval_mode}", "status": "done"},
            {"title": "3. RRF Fusion", "detail": "k_rrf = 60" if req.retrieval_mode == "hybrid" else "Single retriever", "status": "done" if req.retrieval_mode == "hybrid" else "skipped"},
            {"title": "4. BGE Reranker", "detail": "bge-reranker-v2-m3" if req.rerank else "Disabled", "status": "done" if req.rerank else "skipped"},
            {"title": "5. XLM-R Large Reader", "detail": f"k_read = {req.k_read}", "status": "done"},
            {"title": "6. Rank Selection", "detail": f"alpha = {req.alpha:.1f}", "status": "done"},
        ],
        "stage_timings_ms": {
            "language_detection_ms": language_detection_ms,
            "bm25_retrieval_ms": bm25_retrieval_ms,
            "dense_retrieval_ms": dense_retrieval_ms,
            "rrf_fusion_ms": rrf_fusion_ms,
            "bge_reranking_ms": bge_reranking_ms,
            "xlmr_reader_ms": xlmr_reader_ms,
            "total_ms": total_ms,
        },
        "total_ms": total_ms,
    }


FRONTEND_DIST = Path(__file__).resolve().parent.parent / "frontend" / "dist"
if FRONTEND_DIST.exists():
    @app.get("/")
    def serve_index():
        return FileResponse(FRONTEND_DIST / "index.html")

    app.mount("/", StaticFiles(directory=str(FRONTEND_DIST)), name="frontend")
