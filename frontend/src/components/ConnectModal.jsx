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
        text: "Please enter a valid URL (for example, http://localhost:8000).",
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
        text: `Connected. Model: ${data.reader_model || "reader_large_ft"} | Device: ${data.device || "cpu"} | Passages: ${data.corpus_size ?? 0}`,
      });
      onConnected(cleanUrl);
    } catch (err) {
      setStatusMsg({
        ok: false,
        text: `Could not reach ${cleanUrl}/api/health (${err.message}).`,
      });
      onDisconnected();
    } finally {
      setTesting(false);
    }
  }

  return (
    <div className="modal-backdrop" role="dialog" aria-modal="true" aria-labelledby="connectModalTitle">
      <div className="modal-card">
        <div className="modal-header">
          <h2 id="connectModalTitle">Connect Model Backend</h2>
          <button type="button" className="icon-btn" onClick={onClose} aria-label="Close">
            &times;
          </button>
        </div>

        <p className="modal-desc">
          Enter the FastAPI server URL serving <code>reader_large_ft</code>. Connection status is verified via <code>GET /api/health</code>.
        </p>

        <div style={{ marginBottom: "10px" }}>
          <span className="field-label" style={{ display: "block", marginBottom: "6px" }}>
            Current status:{" "}
            <strong style={{ color: isLive ? "var(--success)" : "var(--text)" }}>
              {isLive ? "Connected" : "Disconnected"}
            </strong>
          </span>
          <label htmlFor="apiBaseUrl" className="field-label" style={{ display: "block", marginBottom: "4px" }}>
            Backend API Base URL
          </label>
          <input
            id="apiBaseUrl"
            type="url"
            className="input"
            value={urlInput}
            onChange={(e) => setUrlInput(e.target.value)}
            placeholder="http://localhost:8000"
          />
        </div>

        {statusMsg && (
          <div className={`alert ${statusMsg.ok ? "alert-success" : "alert-error"}`}>
            {statusMsg.text}
          </div>
        )}

        <div className="modal-actions">
          <button type="button" className="btn btn-secondary" onClick={onClose}>
            Close
          </button>
          <button type="button" className="btn btn-primary" disabled={testing} onClick={handleTest}>
            {testing ? "Testing..." : "Verify & Connect"}
          </button>
        </div>
      </div>
    </div>
  );
}
