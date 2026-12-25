"""
Prepare the IndicQA retrieval corpus, multilingual-e5-base passage embeddings,
and TF-IDF + LogisticRegression language classifier from ai4bharat/IndicQA,
matching the Kaggle notebook's preprocessing and passage-level split.
Supports reusing existing corpus.json / lang_clf.pkl and resuming interrupted
embedding generation via a NumPy memory-mapped file and progress checkpoint.
"""

import json
import math
import os
import pickle
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from datasets import load_dataset
from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

SEED = 42
LANGS = ["hi", "bn", "ta", "te", "mr", "gu", "kn", "ml", "or", "pa", "as"]
DATA_DIR = Path(__file__).resolve().parent / "data"
BATCH_SIZE = 64
EMB_MODEL = "intfloat/multilingual-e5-base"


def clean_answers(ctx: str, texts, starts):
    new_t, new_s, fixed = [], [], 0
    for t, s in zip(texts, starts):
        if not t.strip():
            continue
        if ctx[s : s + len(t)] == t:
            new_t.append(t)
            new_s.append(s)
        else:
            j = ctx.find(t)
            if j >= 0:
                new_t.append(t)
                new_s.append(j)
                fixed += 1
    return new_t, new_s, fixed


def prepare_corpus_and_classifier():
    corpus_path = DATA_DIR / "corpus.json"
    clf_path = DATA_DIR / "lang_clf.pkl"

    if corpus_path.exists() and clf_path.exists():
        print(f"Reusing existing corpus ({corpus_path}) and classifier ({clf_path}).")
        with open(corpus_path, "r", encoding="utf-8") as f:
            corpus_data = json.load(f)
        return corpus_data["passages"]

    print("Downloading ai4bharat/IndicQA and building corpus + language classifier...")
    rows, fixed_total, dropped = [], 0, 0
    for lg in LANGS:
        d = load_dataset(
            "ai4bharat/IndicQA",
            data_files=f"indicqa.{lg}/test/*.parquet",
            revision="refs/convert/parquet",
        )
        for split in d.keys():
            for ex in d[split]:
                nt, ns, fx = clean_answers(
                    ex["context"],
                    ex["answers"]["text"],
                    ex["answers"]["answer_start"],
                )
                fixed_total += fx
                if not nt:
                    dropped += 1
                    continue
                rows.append(
                    dict(
                        lang=lg,
                        question=ex["question"],
                        context=ex["context"],
                        answers=dict(text=nt, answer_start=ns),
                    )
                )

    df = pd.DataFrame(rows)
    print(f"IndicQA repaired: {fixed_total} | dropped: {dropped} | total: {len(df)}")

    passages = sorted(df.context.unique())
    pid = {c: i for i, c in enumerate(passages)}
    df["gold"] = df.context.map(pid)

    perm = np.random.permutation(len(passages))
    n = len(passages)
    split_of = {}
    for r, i in enumerate(perm):
        split_of[int(i)] = "train" if r < 0.7 * n else ("val" if r < 0.8 * n else "test")
    df["split"] = df.gold.map(split_of)

    passage_langs = (
        df.groupby("gold")["lang"].first().reindex(range(len(passages))).tolist()
    )

    with open(corpus_path, "w", encoding="utf-8") as f:
        json.dump({"passages": passages, "langs": passage_langs}, f, ensure_ascii=False)
    print(f"Saved {len(passages)} unique passages to {corpus_path}")

    trq = df[df.split == "train"]
    vec = TfidfVectorizer(
        analyzer="char_wb", ngram_range=(1, 4), sublinear_tf=True, min_df=2
    )
    clf = LogisticRegression(max_iter=1000, C=10).fit(
        vec.fit_transform(trq.question), trq.lang
    )
    with open(clf_path, "wb") as f:
        pickle.dump({"vec": vec, "clf": clf}, f)
    print(f"Saved TF-IDF language classifier to {clf_path}")

    return passages


def write_checkpoint(ckpt_path: Path, payload: dict):
    tmp_path = ckpt_path.with_suffix(".json.tmp")
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    os.replace(tmp_path, ckpt_path)


def encode_passages_resumable(passages, device: str):
    emb_path = DATA_DIR / "passage_emb.npy"
    mmap_path = DATA_DIR / "passage_emb.mmap"
    ckpt_path = DATA_DIR / "passage_emb_progress.json"

    num_passages = len(passages)
    total_batches = math.ceil(num_passages / BATCH_SIZE)

    if emb_path.exists():
        existing = np.load(emb_path, mmap_mode="r")
        if existing.shape[0] == num_passages and np.isfinite(existing).all():
            print(f"Valid embeddings already exist at {emb_path} {existing.shape}. Skipping.")
            return
        print(f"Existing {emb_path} is incomplete or invalid; regenerating.")

    print(f"Loading {EMB_MODEL} on device={device}...")
    enc = SentenceTransformer(EMB_MODEL, device=device)
    emb_dim = enc.get_sentence_embedding_dimension()

    completed_batches = 0
    if ckpt_path.exists() and mmap_path.exists():
        with open(ckpt_path, "r", encoding="utf-8") as f:
            ckpt = json.load(f)
        if (
            ckpt.get("num_passages") == num_passages
            and ckpt.get("batch_size") == BATCH_SIZE
            and ckpt.get("dim") == emb_dim
        ):
            completed_batches = int(ckpt.get("completed_batches", 0))
            print(
                f"Resuming embedding generation from batch {completed_batches}/{total_batches}..."
            )
        else:
            print("Checkpoint metadata mismatch; starting embedding generation from batch 0.")

    mmap_mode = "r+" if completed_batches > 0 and mmap_path.exists() else "w+"
    emb_mmap = np.memmap(
        mmap_path, dtype=np.float32, mode=mmap_mode, shape=(num_passages, emb_dim)
    )

    for batch_idx in range(completed_batches, total_batches):
        start = batch_idx * BATCH_SIZE
        end = min(start + BATCH_SIZE, num_passages)
        batch_texts = ["passage: " + p for p in passages[start:end]]

        batch_emb = enc.encode(
            batch_texts,
            batch_size=BATCH_SIZE,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        emb_mmap[start:end] = np.asarray(batch_emb, dtype=np.float32)
        emb_mmap.flush()

        write_checkpoint(
            ckpt_path,
            {
                "completed_batches": batch_idx + 1,
                "total_batches": total_batches,
                "num_passages": num_passages,
                "batch_size": BATCH_SIZE,
                "dim": emb_dim,
            },
        )
        print(
            f"Completed batch {batch_idx + 1}/{total_batches} ({end}/{num_passages} passages)"
        )

    if emb_mmap.shape != (num_passages, emb_dim):
        raise ValueError(
            f"Unexpected embedding shape {emb_mmap.shape}, expected {(num_passages, emb_dim)}"
        )
    if not np.isfinite(emb_mmap).all():
        raise ValueError("Generated embeddings contain non-finite (NaN or Inf) values.")

    final_emb = np.array(emb_mmap, dtype=np.float32)
    del emb_mmap

    tmp_emb_path = DATA_DIR / "passage_emb.tmp.npy"
    np.save(tmp_emb_path, final_emb)
    os.replace(tmp_emb_path, emb_path)

    if mmap_path.exists():
        mmap_path.unlink()
    if ckpt_path.exists():
        ckpt_path.unlink()

    print(f"Validated and saved passage embeddings {final_emb.shape} to {emb_path}")


def main():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Running prepare_data.py on device={device}...")

    passages = prepare_corpus_and_classifier()
    encode_passages_resumable(passages, device)


if __name__ == "__main__":
    main()
