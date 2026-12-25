import React, { useState } from "react";

export default function ConnectModal({
  apiUrl,
  isLive,
  onClose,
  onConnected,
  onDisconnected,
}) {
  const [urlInput, setUrlInput] = useState(apiUrl);
  const [statusMsg, setStatusMsg] = useState(null);
  const [testing, setTesting] = useState(false);

  async function handleTest() {
    const cleanUrl = urlInput.trim().replace(/\/+$/, "");
    try {
      new URL(cleanUrl);
    } catch {
      setStatusMsg({
        ok: false,
        text: "Enter a valid URL (for example, http://localhost:8000).",
      });
      onDisconnected();
      return;
    }

    setTesting(true);
    setStatusMsg(null);
    try {
      const res = await fetch(`${cleanUrl}/api/health`, {
        signal: AbortSignal.timeout(3000),
      });
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const data = await res.json();

      if (data.status !== "ok") {
        const errText =
          Array.isArray(data.errors) && data.errors.length > 0
            ? data.errors.join(" ")
            : `Backend reported status "${data.status}".`;
        setStatusMsg({ ok: false, text: errText });
        onDisconnected();
        return;
      }

      setStatusMsg({
        ok: true,
        text: `Connected (${data.device || "cpu"}, ${data.corpus_size ?? 0} passages).`,
      });
      onConnected(cleanUrl);
    } catch (err) {
      setStatusMsg({
        ok: false,
        text: `Unable to reach ${cleanUrl}/api/health (${err.message}).`,
      });
      onDisconnected();
    } finally {
      setTesting(false);
    }
  }

  return (
    <div className="modal-backdrop" role="dialog" aria-modal="true" aria-labelledby="connectTitle">
      <div className="modal-card">
        <div className="modal-head">
          <h2 id="connectTitle" className="modal-title">Backend Connection</h2>
          <button type="button" className="ghost-btn" onClick={onClose} aria-label="Close">
            Close
          </button>
        </div>

        <p className="intro-subtitle" style={{ fontSize: "13px", marginBottom: "14px" }}>
          Status: <strong>{isLive ? "Connected" : "Disconnected"}</strong>. Verified via{" "}
          <code>/api/health</code>.
        </p>

        <label htmlFor="apiBaseUrl" className="context-label">
          FastAPI Server URL
        </label>
        <input
          id="apiBaseUrl"
          type="url"
          className="url-input"
          value={urlInput}
          onChange={(e) => setUrlInput(e.target.value)}
          placeholder="http://localhost:8000"
        />

        {statusMsg && (
          <div className={`notice ${statusMsg.ok ? "success" : ""}`} style={{ marginTop: "12px" }}>
            {statusMsg.text}
          </div>
        )}

        <div className="modal-actions">
          <button type="button" className="btn-secondary" onClick={onClose}>
            Cancel
          </button>
          <button type="button" className="btn-ask" disabled={testing} onClick={handleTest}>
            {testing ? "Verifying..." : "Verify & Connect"}
          </button>
        </div>
      </div>
    </div>
  );
}
