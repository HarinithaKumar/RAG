import React from "react";
import { LANG_BENCHMARKS, SYSTEM_RESULTS } from "../data/benchmarks.js";

export default function BenchmarksTab() {
  return (
    <div className="bench-stack">
      <div className="section-header">
        <h2 className="page-title">Benchmarks &amp; Ablations</h2>
        <p className="page-desc">
          Evaluation on a 1,000-question held-out IndicQA test sample across 11 Indic languages (k_read = 2, &alpha; = 3.0).
        </p>
      </div>

      {/* Restrained KPI Cards */}
      <div className="kpi-grid">
        <div className="surface kpi-card">
          <span className="kpi-label">Hit@1 (Proposed)</span>
          <span className="kpi-value">85.6%</span>
          <span className="kpi-note">+23.0 pts vs. Hybrid w/o Rerank</span>
        </div>
        <div className="surface kpi-card">
          <span className="kpi-label">MRR</span>
          <span className="kpi-value">0.89</span>
          <span className="kpi-note">Hit@10: 96.0%</span>
        </div>
        <div className="surface kpi-card">
          <span className="kpi-label">Exact Match (EM)</span>
          <span className="kpi-value">51.1%</span>
          <span className="kpi-note">Normalized Indic evaluation</span>
        </div>
        <div className="surface kpi-card">
          <span className="kpi-label">F1 Score (End-to-End)</span>
          <span className="kpi-value">64.84%</span>
          <span className="kpi-note">Oracle upper bound: 71.64%</span>
        </div>
      </div>

      {/* Comparison Table */}
      <div className="surface card-pad">
        <div className="card-title-row">
          <h3>System Comparison (1,000-Question Test Sample)</h3>
          <span className="badge mono">k_read = 2, alpha = 3.0</span>
        </div>
        <div className="table-wrap">
          <table className="data-table">
            <thead>
              <tr>
                <th>System</th>
                <th>Hit@1 (%)</th>
                <th>Hit@3 (%)</th>
                <th>Hit@5 (%)</th>
                <th>Hit@10 (%)</th>
                <th>MRR</th>
                <th>EM (%)</th>
                <th>F1 (%)</th>
              </tr>
            </thead>
            <tbody>
              {SYSTEM_RESULTS.map((row) => (
                <tr
                  key={row.name}
                  className={row.highlight ? "row-highlight" : row.muted ? "row-muted" : ""}
                >
                  <td>{row.highlight ? <strong>{row.name}</strong> : row.name}</td>
                  <td>{row.highlight ? <strong>{row.hit1}</strong> : row.hit1}</td>
                  <td>{row.highlight ? <strong>{row.hit3}</strong> : row.hit3}</td>
                  <td>{row.highlight ? <strong>{row.hit5}</strong> : row.hit5}</td>
                  <td>{row.highlight ? <strong>{row.hit10}</strong> : row.hit10}</td>
                  <td>{row.highlight ? <strong>{row.mrr}</strong> : row.mrr}</td>
                  <td>{row.highlight ? <strong>{row.em}</strong> : row.em}</td>
                  <td>{row.highlight ? <strong>{row.f1}</strong> : row.f1}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <p className="oracle-note">
          Note: <strong>Oracle Passage + Reader</strong> is an offline upper-bound experiment that provides the gold passage directly to the reader; it is not a deployable retrieval configuration.
        </p>
      </div>

      {/* Per-Language F1 */}
      <div className="surface card-pad">
        <div className="card-title-row">
          <h3>Per-Language F1 Scores (Macro-Mean: 65.48%)</h3>
          <span className="badge">11 Indic Languages</span>
        </div>
        <div className="lang-table-grid">
          {LANG_BENCHMARKS.map((item) => (
            <div key={item.code} className="lang-row">
              <span>
                {item.name} <span className="field-label">({item.code})</span>
              </span>
              <strong className="mono">{item.f1.toFixed(2)}%</strong>
            </div>
          ))}
        </div>
      </div>

      {/* Pipeline Architecture & Hyperparameters */}
      <div className="surface card-pad">
        <div className="card-title-row">
          <h3>Pipeline Architecture &amp; Training Configuration</h3>
          <span className="badge">Kaggle Notebook</span>
        </div>
        <div className="tech-grid" style={{ marginTop: 0 }}>
          <div className="tech-cell">
            <span className="tech-k">Reader Backbone</span>
            <span className="tech-v mono">deepset/xlm-roberta-large-squad2</span>
          </div>
          <div className="tech-cell">
            <span className="tech-k">Fine-Tuned Checkpoint</span>
            <span className="tech-v mono">reader_large_ft</span>
          </div>
          <div className="tech-cell">
            <span className="tech-k">Dense Retriever</span>
            <span className="tech-v mono">intfloat/multilingual-e5-base</span>
          </div>
          <div className="tech-cell">
            <span className="tech-k">Cross-Encoder Reranker</span>
            <span className="tech-v mono">BAAI/bge-reranker-v2-m3</span>
          </div>
          <div className="tech-cell">
            <span className="tech-k">Language Classifier</span>
            <span className="tech-v">TF-IDF (char_wb 1–4) + LogisticRegression (C=10)</span>
          </div>
          <div className="tech-cell">
            <span className="tech-k">Training Setup</span>
            <span className="tech-v">9,228 train Qs &middot; 3 epochs &middot; 4,308 steps &middot; loss 0.58</span>
          </div>
        </div>
      </div>
    </div>
  );
}
