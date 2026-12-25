import React, { useState } from "react";
import { LANGUAGES, SAMPLES } from "../data/benchmarks.js";

const LANG_NAMES = {
  hi: "Hindi",
  bn: "Bengali",
  ta: "Tamil",
  te: "Telugu",
  mr: "Marathi",
  gu: "Gujarati",
  kn: "Kannada",
  ml: "Malayalam",
  or: "Odia",
  pa: "Punjabi",
  as: "Assamese",
};

function HighlightedPassage({ text, span }) {
  if (!span || !span.trim()) return <>{text}</>;
  const trimmed = span.trim();
  const idx = text.indexOf(trimmed);
  if (idx === -1) return <>{text}</>;
  return (
    <>
      {text.slice(0, idx)}
      <mark className="editorial-mark">{trimmed}</mark>
      {text.slice(idx + trimmed.length)}
    </>
  );
}

export default function QaPlayground({ apiUrl }) {
  const [selectedLang, setSelectedLang] = useState("auto");
  const [question, setQuestion] = useState("");
  const [useCustomContext, setUseCustomContext] = useState(false);
  const [customContext, setCustomContext] = useState("");
  const [showOptions, setShowOptions] = useState(false);
  const [retrievalMode, setRetrievalMode] = useState("hybrid");
  const [rerank, setRerank] = useState(true);
  const [languageFilter, setLanguageFilter] = useState(true);
  const [kRead, setKRead] = useState(2);
  const [alpha, setAlpha] = useState(3.0);

  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [result, setResult] = useState(null);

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

    try {
      const res = await fetch(`${apiUrl}/api/ask`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });

      const body = await res.json().catch(() => null);
      if (!res.ok) {
        throw new Error(body?.detail || `Request failed with HTTP ${res.status}`);
      }

      setResult(body);
    } catch (err) {
      setError(
        err.name === "TypeError"
          ? `Unable to reach backend at ${apiUrl}. Open Connection in the header to verify the server.`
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
  const detectedLangLabel = result?.predicted_language
    ? LANG_NAMES[result.predicted_language] || result.predicted_language
    : null;

  return (
    <div className="editorial-column">
      <div className="intro-block">
        <h2 className="intro-title">Knowledge, in every Indian language.</h2>
        <p className="intro-subtitle">
          IndicQA retrieves authoritative passages across eleven Indian languages and extracts direct, grounded answers from verified text.
        </p>
      </div>

      {/* Question Composer */}
      <div className="composer">
        <textarea
          id="questionInput"
          className="composer-textarea"
          rows={3}
          value={question}
          onChange={(e) => setQuestion(e.target.value)}
          onKeyDown={handleKeyDown}
          placeholder="Ask a question in Hindi, Tamil, Bengali, Telugu, Marathi, Gujarati, Kannada, Malayalam, Odia, Punjabi, or Assamese..."
        />

        {useCustomContext && (
          <div className="composer-context">
            <label htmlFor="customCtx" className="context-label">
              Custom passage (answers will be extracted directly from this text)
            </label>
            <textarea
              id="customCtx"
              className="context-input"
              rows={4}
              value={customContext}
              onChange={(e) => setCustomContext(e.target.value)}
              placeholder="Paste a passage in any Indic language..."
            />
          </div>
        )}

        <div className="composer-footer">
          <div className="composer-controls">
            <select
              aria-label="Query language"
              className="lang-select"
              value={selectedLang}
              onChange={(e) => setSelectedLang(e.target.value)}
            >
              {LANGUAGES.map((lang) => (
                <option key={lang.code} value={lang.code}>
                  {lang.label}
                </option>
              ))}
            </select>

            <label className="check-control">
              <input
                type="checkbox"
                checked={useCustomContext}
                onChange={(e) => setUseCustomContext(e.target.checked)}
              />
              <span>Custom passage</span>
            </label>

            <button
              type="button"
              className="ghost-btn"
              onClick={() => setShowOptions((v) => !v)}
            >
              {showOptions ? "Hide options" : "Options"}
            </button>
          </div>

          <div className="composer-submit">
            {(question || result) && (
              <button
                type="button"
                className="ghost-btn"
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
              className="btn-ask"
              disabled={loading || !question.trim()}
              onClick={() => executeAsk()}
            >
              {loading ? "Reading..." : "Ask"}
            </button>
          </div>
        </div>
      </div>

      {/* Discreet Retrieval Options */}
      {showOptions && (
        <div className="options-drawer">
          <div className="option-cell">
            <label htmlFor="retrievalMode">Retrieval method</label>
            <select
              id="retrievalMode"
              className="lang-select"
              value={retrievalMode}
              onChange={(e) => setRetrievalMode(e.target.value)}
            >
              <option value="hybrid">Hybrid (BM25 + Dense + RRF)</option>
              <option value="dense">Dense (multilingual-e5-base)</option>
              <option value="bm25">Sparse (BM25)</option>
            </select>
          </div>

          <div className="option-cell">
            <span>Filtering &amp; reranking</span>
            <label className="check-control">
              <input
                type="checkbox"
                checked={rerank}
                onChange={(e) => setRerank(e.target.checked)}
              />
              <span>Cross-encoder reranking</span>
            </label>
            <label className="check-control">
              <input
                type="checkbox"
                checked={languageFilter}
                onChange={(e) => setLanguageFilter(e.target.checked)}
              />
              <span>Language filtering</span>
            </label>
          </div>

          <div className="option-cell">
            <span>Passages read: <strong className="tabular">{kRead}</strong></span>
            <input
              type="range"
              min="1"
              max="5"
              step="1"
              value={kRead}
              onChange={(e) => setKRead(Number(e.target.value))}
            />
          </div>

          <div className="option-cell">
            <span>Rank decay: <strong className="tabular">{alpha.toFixed(1)}</strong></span>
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
      )}

      {/* Understated Example Links */}
      <div className="examples-line">
        <span>Try an example:</span>
        {SAMPLES.map((s) => (
          <button
            key={s.lang}
            type="button"
            className="example-text-btn"
            onClick={() => {
              setQuestion(s.question);
              setSelectedLang("auto");
              if (useCustomContext) setCustomContext(s.passage);
              executeAsk(s.question, s.passage);
            }}
          >
            {s.label}
          </button>
        ))}
      </div>

      {error && <div className="notice">{error}</div>}

      {loading && (
        <p className="loading-line">Retrieving passages and extracting the answer…</p>
      )}

      {!loading && result && (
        <>
          <section className="answer-section" aria-live="polite">
            <div className="answer-kicker">
              Answer{detectedLangLabel ? ` · ${detectedLangLabel}` : ""}
            </div>
            <p className="answer-body">
              {result.answer ? result.answer : "No answer span could be extracted from the retrieved passages."}
            </p>
          </section>

          {passages.length > 0 && (
            <section className="sources-section">
              <div className="sources-header">
                <h3 className="sources-title">Supporting Sources</h3>
              </div>
              <ol className="sources-list">
                {passages.map((p, idx) => (
                  <li
                    key={`${p.rank}-${p.passage_id}`}
                    className={`source-entry ${p.selected ? "primary" : ""}`}
                  >
                    <span className="source-num tabular">{idx + 1}.</span>
                    <div className="source-passage">
                      <HighlightedPassage text={p.text} span={p.answer_span} />
                    </div>
                  </li>
                ))}
              </ol>
            </section>
          )}
        </>
      )}
    </div>
  );
}
