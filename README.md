# IndicQA Hybrid RAG — FastAPI Backend

FastAPI inference server for the **Language-Aware Hybrid Retrieval-Augmented Question Answering** system on **IndicQA** across 11 Indic languages (`hi`, `bn`, `ta`, `te`, `mr`, `gu`, `kn`, `ml`, `or`, `pa`, `as`).

## Pipeline Components

- **Language Identification**: TF-IDF (`char_wb` 1–4) + `LogisticRegression` (with Unicode script fallback)
- **Sparse Retrieval**: `BM25Okapi` (top-30)
- **Dense Retrieval**: `intfloat/multilingual-e5-base` (top-30)
- **Rank Fusion**: Reciprocal Rank Fusion (`k = 60`)
- **Cross-Encoder Reranking**: `BAAI/bge-reranker-v2-m3`
- **Extractive Reader**: Fine-tuned `deepset/xlm-roberta-large-squad2` (`reader_large_ft`) with rank-weighted answer selection (`S_final = S* / [1 + alpha * (r - 1)]`)

## Setup & Running Locally

### 1. Place Your Trained Model Checkpoint
Place your exported `/kaggle/working/reader_large_ft` folder at `backend/reader_large_ft/` (containing `config.json`, `model.safetensors`, `tokenizer.json`, and `tokenizer_config.json`), or set the `READER_MODEL_DIR` environment variable.

### 2. Install Dependencies
```bash
cd backend
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```
*(On Windows, PyTorch requires the Microsoft Visual C++ Redistributable x64.)*

### 3. Prepare the IndicQA Corpus & Embeddings
Download `ai4bharat/IndicQA`, train the TF-IDF language classifier, and generate `backend/data/corpus.json`, `backend/data/lang_clf.pkl`, and `backend/data/passage_emb.npy` (resumable if interrupted):
```bash
python prepare_data.py
```

### 4. Start the FastAPI Server
```bash
uvicorn app:app --host 0.0.0.0 --port 8000
```

## API Endpoints

- **`GET /api/health`**: Returns server status, active device (`cpu` or `cuda`), loaded reader checkpoint path, corpus passage count, and any startup errors.
- **`POST /api/ask`**: Runs the full retrieval + reranking + extractive QA pipeline (or direct reader inference when `custom_context` is provided) and returns the extracted answer span, scores, 6-stage trace, and ranked passages.
