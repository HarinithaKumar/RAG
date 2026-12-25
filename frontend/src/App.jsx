import React, { useEffect, useState } from "react";
import QaPlayground from "./components/QaPlayground.jsx";
import BenchmarksTab from "./components/BenchmarksTab.jsx";
import ConnectModal from "./components/ConnectModal.jsx";

export default function App() {
  const [activeTab, setActiveTab] = useState("qa");
  const [apiUrl, setApiUrl] = useState(
    () => localStorage.getItem("indicqa_api_url") || "http://localhost:8000"
  );
  const [isLive, setIsLive] = useState(false);
  const [showModal, setShowModal] = useState(false);

  useEffect(() => {
    let cancelled = false;
    fetch(`${apiUrl}/api/health`, { signal: AbortSignal.timeout(2500) })
      .then((res) => res.ok && res.json())
      .then((data) => {
        if (!cancelled) {
          setIsLive(Boolean(data && data.status === "ok"));
        }
      })
      .catch(() => {
        if (!cancelled) setIsLive(false);
      });
    return () => {
      cancelled = true;
    };
  }, [apiUrl]);

  return (
    <div className="app-shell">
      <header className="topbar">
        <div className="topbar-inner">
          <div className="topbar-left">
            <div className="brand-mark" aria-hidden="true">
              अ
            </div>
            <div>
              <h1 className="brand-title">IndicQA</h1>
              <p className="brand-subtitle">Hybrid RAG for 11 Indic Languages</p>
            </div>
          </div>

          <div className="topbar-right">
            <nav className="topbar-nav" role="tablist" aria-label="Primary navigation">
              <button
                type="button"
                role="tab"
                aria-selected={activeTab === "qa"}
                className={`nav-tab ${activeTab === "qa" ? "active" : ""}`}
                onClick={() => setActiveTab("qa")}
              >
                QA Playground
              </button>
              <button
                type="button"
                role="tab"
                aria-selected={activeTab === "benchmarks"}
                className={`nav-tab ${activeTab === "benchmarks" ? "active" : ""}`}
                onClick={() => setActiveTab("benchmarks")}
              >
                Benchmarks
              </button>
            </nav>

            <div className="header-actions">
              <div
                className={`status-pill ${isLive ? "connected" : ""}`}
                title={isLive ? `Connected to ${apiUrl}` : "Backend not connected"}
              >
                <span className="status-dot" />
                <span>{isLive ? "Connected" : "Disconnected"}</span>
              </div>
              <button
                type="button"
                className="btn btn-secondary"
                onClick={() => setShowModal(true)}
              >
                Connect Model
              </button>
            </div>
          </div>
        </div>
      </header>

      <main className="main-content">
        {activeTab === "qa" ? (
          <QaPlayground apiUrl={apiUrl} isLive={isLive} />
        ) : (
          <BenchmarksTab />
        )}
      </main>

      {showModal && (
        <ConnectModal
          apiUrl={apiUrl}
          isLive={isLive}
          onClose={() => setShowModal(false)}
          onConnected={(newUrl) => {
            setApiUrl(newUrl);
            localStorage.setItem("indicqa_api_url", newUrl);
            setIsLive(true);
          }}
          onDisconnected={() => {
            setIsLive(false);
          }}
        />
      )}
    </div>
  );
}
