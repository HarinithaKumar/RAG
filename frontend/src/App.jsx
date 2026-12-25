import React, { useEffect, useState } from "react";
import QaPlayground from "./components/QaPlayground.jsx";
import ConnectModal from "./components/ConnectModal.jsx";

export default function App() {
  const [apiUrl, setApiUrl] = useState(
    () => localStorage.getItem("indicqa_api_url") || "http://localhost:8000"
  );
  const [isLive, setIsLive] = useState(false);
  const [showModal, setShowModal] = useState(false);

  useEffect(() => {
    let cancelled = false;
    fetch(`${apiUrl}/api/health`, { signal: AbortSignal.timeout(2500) })
      .then((res) => (res.ok ? res.json() : null))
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
      <header className="masthead">
        <div className="masthead-inner">
          <h1 className="wordmark">IndicQA</h1>

          <button
            type="button"
            className="conn-link"
            onClick={() => setShowModal(true)}
            title={isLive ? `Connected to ${apiUrl}` : "Backend disconnected"}
          >
            <span className={`conn-dot ${isLive ? "online" : ""}`} />
            <span>Connection</span>
          </button>
        </div>
      </header>

      <main className="main-content">
        <QaPlayground apiUrl={apiUrl} />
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
