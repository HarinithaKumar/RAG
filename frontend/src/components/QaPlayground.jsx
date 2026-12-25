import React, { useState } from "react";
import { LANGUAGES, SAMPLES } from "../data/benchmarks.js";

function HighlightedPassage({ text, span }) {
  if (!span || !span.trim()) return <>{text}</>;
  const trimmed = span.trim();
  const idx = text.indexOf(trimmed);
  if (idx === -1) return <>{text}</>;
  return (
    <>
      {text.slice(0, idx)}
      <mark className="span-highlight">{trimmed}</mark>
      {text.slice(idx + trimmed.length)}
    </>
  );
}

export default function QaPlayground({ apiUrl }) {
  const [selectedLang, setSelectedLang] = useState("auto");
  const [question, setQuestion] = useState("");
  const [useCustomContext, setUseCustomContext] = useState(false);
  const [customContext, setCustomContext] = useState("");
  const [retrievalMode, setRetrievalMode] = useState("hybrid");
  const [rerank, setRerank] = useState(true);
  const [languageFilter, setLanguageFilter] = useState(true);
  const [kRead, setKRead] = useState(2);
  const [alpha, setAlpha] = useState(3.0);

  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [result, setResult] = useState(null);
  const [lastConfig, setLastConfig] = useState(null);
  const [resultTab, setResultTab] = useState("answer");

  async function executeAsk(overrideQuestion, overrideContext) {
    const q = (overrideQuestion ?? question).trim();
    if (!q || loading) return;

    const payload = {
      question: q,
      language: selectedLang,
      custom_context: useCustomContext ? (overrideContext ?? customContext).trim() || null : null,
      retrieval_mode: retrievalMode,
      rerank,
      language_filter: languageFilter,
      k_read: kRead,
      alpha,
    };

    setLoading(true);
    setError("");
    const t0 = performance.now();

    try {
      const res = await fetch(`${apiUrl}/api/ask`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });

      const body = await res.json().catch(() => null);
      if (!res.ok) {
        const msg = body?.detail || `Request failed with HTTP ${res.status}`;
        throw new Error(msg);
      }

      const latencyMs = Math.round(performance.now() - t0);
      setResult({ ...body, latencyMs });
      setLastConfig(payload);
      setResultTab("answer");
    } catch (err) {
      setError(
        err.name === "TypeError"
          ? `Could not reach backend at ${apiUrl}. Start FastAPI or check Connect Model.`
          : err.message
      );
    } finally {
      setLoading(false);
    }
  }

  function handleKeyDown(e) {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      executeAsk();
    }
  }

  const passages = result?.passages || [];
  const trace = result?.trace || [];
  const selectedPassage = passages.find((p) => p.selected);

  return (
    <div className="qa-workspace">
      <div className="section-header">
        <h2 className="page-title">Ask in Your Language</h2>
        <p className="page-desc">
          Query the 11-language IndicQA corpus using language-aware BM25 + multilingual-e5-base retrieval, BGE reranking, and the fine-tuned XLM-RoBERTa Large reader.
        </p>
      </div>

      {/* Query Card */}
      <div className="surface query-card">
        <div className="query-toolbar">
          <div className="toolbar-group">
            <label htmlFor="langSelect" className="field-label">
              Language
            </label>
            <select
              id="langSelect"
              className="select"
              value={selectedLang}
              onChange={(e) => setSelectedLang(e.target.value)}
            >
              {LANGUAGES.map((lang) => (
                <option key={lang.code} value={lang.code}>
                  {lang.label}
                </option>
              ))}
            </select>
          </div>

          <div className="toolbar-group">
            <label className="checkbox-label">
              <input
                type="checkbox"
                checked={useCustomContext}
                onChange={(e) => setUseCustomContext(e.target.checked)}
              />
              <span>Custom context</span>
            </label>
          </div>
        </div>

        <textarea
          id="questionInput"
          className="textarea"
          rows={3}
          value={question}
          onChange={(e) => setQuestion(e.target.value)}
          onKeyDown={handleKeyDown}
          placeholder="Type a question in Hindi, Tamil, Bengali, Telugu, Marathi, Gujarati, Kannada, Malayalam, Odia, Punjabi, or Assamese (Press Enter to ask, Shift+Enter for new line)..."
        />

        {useCustomContext && (
          <div style={{ marginTop: "10px" }}>
            <label htmlFor="customCtx" className="field-label" style={{ display: "block", marginBottom: "4px" }}>
              Custom Context Passage (bypasses corpus retrieval)
            </label>
            <textarea
              id="customCtx"
              className="textarea"
              rows={4}
              value={customContext}
              onChange={(e) => setCustomContext(e.target.value)}
              placeholder="Paste a passage here to run the fine-tuned XLM-R Large reader directly..."
            />
          </div>
        )}

        <div className="samples-row">
          <span className="field-label">Examples:</span>
          {SAMPLES.map((s) => (
            <button
              key={s.lang}
              type="button"
              className="sample-chip"
              onClick={() => {
                setQuestion(s.question);
                setSelectedLang("auto");
                if (useCustomContext) setCustomContext(s.passage);
                executeAsk(s.question, s.passage);
              }}
            >
              <strong>{s.label}</strong>
              {s.question.slice(0, 32)}...
            </button>
          ))}
        </div>

        <details className="inline-details">
          <summary>Pipeline Options</summary>
          <div className="controls-grid">
            <div className="control-item">
              <label htmlFor="retrievalMode" className="field-label">
                Retrieval Mode
              </label>
              <select
                id="retrievalMode"
                className="select"
                value={retrievalMode}
                onChange={(e) => setRetrievalMode(e.target.value)}
              >
                <option value="hybrid">Hybrid (BM25 + mE5 + RRF)</option>
                <option value="dense">Dense (multilingual-e5-base)</option>
                <option value="bm25">Sparse (BM25Okapi)</option>
              </select>
            </div>

            <div className="control-item">
              <span className="field-label">Stages</span>
              <label className="checkbox-label">
                <input
                  type="checkbox"
                  checked={rerank}
                  onChange={(e) => setRerank(e.target.checked)}
                />
                <span>BGE Cross-Encoder Rerank</span>
              </label>
              <label className="checkbox-label">
                <input
                  type="checkbox"
                  checked={languageFilter}
                  onChange={(e) => setLanguageFilter(e.target.checked)}
                />
                <span>Language Filter (TF-IDF)</span>
              </label>
            </div>

            <div className="control-item">
              <div className="control-head">
                <span>Passages Read (k_read)</span>
                <span className="mono">{kRead}</span>
              </div>
              <input
                type="range"
                min="1"
                max="5"
                step="1"
                value={kRead}
                onChange={(e) => setKRead(Number(e.target.value))}
              />
            </div>

            <div className="control-item">
              <div className="control-head">
                <span>Rank Decay (&alpha;)</span>
                <span className="mono">{alpha.toFixed(1)}</span>
              </div>
              <input
                type="range"
                min="0"
                max="5"
                step="0.5"
                value={alpha}
                onChange={(e) => setAlpha(Number(e.target.value))}
              />
            </div>
          </div>
        </details>

        <div className="query-footer">
          <div className="options-bar">
            <span className="field-label">
              Mode: <strong className="mono">{retrievalMode}</strong> &middot; Rerank:{" "}
              <strong className="mono">{rerank ? "on" : "off"}</strong> &middot; k_read:{" "}
              <strong className="mono">{kRead}</strong> &middot; &alpha;:{" "}
              <strong className="mono">{alpha.toFixed(1)}</strong>
            </span>
          </div>

          <div className="query-actions">
            {result && (
              <button
                type="button"
                className="btn btn-secondary"
                onClick={() => {
                  setQuestion("");
                  setCustomContext("");
                  setResult(null);
                  setError("");
                }}
              >
                Clear
              </button>
            )}
            <button
              type="button"
              className="btn btn-primary"
              disabled={loading || !question.trim()}
              onClick={() => executeAsk()}
            >
              {loading ? "Asking..." : "Ask"}
            </button>
          </div>
        </div>
      </div>

      {/* API Error */}
      {error && <div className="alert alert-error">{error}</div>}

      {/* Result Area */}
      {!result ? (
        <div className="surface empty-box">
          <h3>No query submitted yet</h3>
          <p>
            Enter a question above or select an example to run retrieval, reranking, and extractive answer span selection against your FastAPI backend.
          </p>
        </div>
      ) : (
        <div className="surface result-card">
          <div className="segmented-header">
            <div className="segmented-tabs" role="tablist" aria-label="Result views">
              <button
                type="button"
                role="tab"
                aria-selected={resultTab === "answer"}
                className={`seg-btn ${resultTab === "answer" ? "active" : ""}`}
                onClick={() => setResultTab("answer")}
              >
                Answer
              </button>
              <button
                type="button"
                role="tab"
                aria-selected={resultTab === "sources"}
                className={`seg-btn ${resultTab === "sources" ? "active" : ""}`}
                onClick={() => setResultTab("sources")}
              >
                Sources ({passages.length})
              </button>
              <button
                type="button"
                role="tab"
                aria-selected={resultTab === "trace"}
                className={`seg-btn ${resultTab === "trace" ? "active" : ""}`}
                onClick={() => setResultTab("trace")}
              >
                Pipeline Trace ({trace.length})
              </button>
            </div>

            <div className="result-meta">
              {result.predicted_language && (
                <span className="badge badge-accent">
                  Detected: {result.predicted_language}
                </span>
              )}
              {result.latencyMs !== undefined && (
                <span className="badge mono">{result.latencyMs} ms</span>
              )}
            </div>
          </div>

          <div className="result-body">
            {resultTab === "answer" && (
              <div>
                <div className="answer-eyebrow">Extracted Answer Span</div>
                <div className="answer-value">
                  {result.answer ? result.answer : "No answer span extracted."}
                </div>

                {(result.final_score !== undefined ||
                  result.reader_score !== undefined ||
                  result.selected_rank !== undefined) && (
                  <div className="score-row">
                    {result.final_score !== undefined && result.final_score !== null && (
                      <span>
                        Final Score (S<sub>final</sub>):{" "}
                        <strong className="mono">{Number(result.final_score).toFixed(4)}</strong>
                      </span>
                    )}
                    {result.reader_score !== undefined && result.reader_score !== null && (
                      <span>
                        Reader Score (S*):{" "}
                        <strong className="mono">{Number(result.reader_score).toFixed(4)}</strong>
                      </span>
                    )}
                    {result.selected_rank !== undefined && result.selected_rank !== null && (
                      <span>
                        Selected Rank: <strong className="mono">#{result.selected_rank}</strong>
                      </span>
                    )}
                  </div>
                )}
              </div>
            )}

            {resultTab === "sources" && (
              <div className="sources-list">
                {passages.length === 0 ? (
                  <p className="page-desc">No source passages returned by the backend.</p>
                ) : (
                  passages.map((p) => (
                    <div
                      key={`${p.rank}-${p.passage_id}`}
                      className={`source-item ${p.selected ? "selected" : ""}`}
                    >
                      <div className="source-head">
                        <div className="toolbar-group">
                          <span className="badge mono">Rank #{p.rank}</span>
                          <span className="badge mono">ID: {p.passage_id}</span>
                          {p.selected && <span className="badge badge-accent">Selected</span>}
                        </div>
                        <div className="source-scores">
                          {p.bge_score !== null && p.bge_score !== undefined && (
                            <span>BGE: {Number(p.bge_score).toFixed(3)}</span>
                          )}
                          {p.reader_score !== null && p.reader_score !== undefined && (
                            <span>Reader: {Number(p.reader_score).toFixed(3)}</span>
                          )}
                          {p.final_score !== null && p.final_score !== undefined && (
                            <span>Final: {Number(p.final_score).toFixed(3)}</span>
                          )}
                        </div>
                      </div>
                      <div className="source-text">
                        <HighlightedPassage text={p.text} span={p.answer_span} />
                      </div>
                    </div>
                  ))
                )}
              </div>
            )}

            {resultTab === "trace" && (
              <div className="trace-timeline">
                {trace.length === 0 ? (
                  <p className="page-desc">No pipeline trace returned by the backend.</p>
                ) : (
                  trace.map((step) => (
                    <div key={step.title} className={`trace-row ${step.status || "done"}`}>
                      <span className="trace-dot" aria-hidden="true" />
                      <span className="trace-name">{step.title}</span>
                      <span className="trace-detail">{step.detail}</span>
                      <span className="trace-status">{step.status || "done"}</span>
                    </div>
                  ))
                )}
              </div>
            )}
          </div>

          {/* Collapsible Advanced Technical Details */}
          <details className="tech-details">
            <summary>Advanced Technical Details</summary>
            <div className="tech-grid">
              <div className="tech-cell">
                <span className="tech-k">Detected Language</span>
                <span className="tech-v mono">{result.predicted_language || "—"}</span>
              </div>
              <div className="tech-cell">
                <span className="tech-k">Retrieval Mode</span>
                <span className="tech-v mono">{lastConfig?.retrieval_mode || "—"}</span>
              </div>
              <div className="tech-cell">
                <span className="tech-k">Selected Passage &amp; Rank</span>
                <span className="tech-v mono">
                  {selectedPassage
                    ? `ID ${selectedPassage.passage_id} (Rank #${result.selected_rank ?? selectedPassage.rank})`
                    : `Rank #${result.selected_rank ?? "—"}`}
                </span>
              </div>
              <div className="tech-cell">
                <span className="tech-k">Reader / Final Score</span>
                <span className="tech-v mono">
                  {result.reader_score !== undefined
                    ? `${Number(result.reader_score).toFixed(4)} / ${Number(result.final_score ?? 0).toFixed(4)}`
                    : "—"}
                </span>
              </div>
              <div className="tech-cell">
                <span className="tech-k">Execution Time</span>
                <span className="tech-v mono">
                  {result.latencyMs !== undefined ? `${result.latencyMs} ms` : "—"}
                </span>
              </div>
              {trace.map((step) => (
                <div key={step.title} className="tech-cell">
                  <span className="tech-k">{step.title}</span>
                  <span className="tech-v">
                    {step.detail} ({step.status})
                  </span>
                </div>
              ))}
            </div>
          </details>
        </div>
      )}
    </div>
  );
}
