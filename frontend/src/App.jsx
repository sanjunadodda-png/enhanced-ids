import { useEffect, useMemo, useState } from "react";

const API = "/api";

function percent(value) {
  if (typeof value !== "number") return "—";
  return `${(value * 100).toFixed(2)}%`;
}

function number(value) {
  return Number(value || 0).toLocaleString();
}

function shortDate(value) {
  if (!value) return "Saved training run";
  const parsed = new Date(value);
  return Number.isNaN(parsed.getTime()) ? value : parsed.toLocaleString();
}

async function readResponse(response) {
  const payload = await response.json().catch(() => ({}));
  if (!response.ok) {
    throw new Error(payload.detail || `Request failed (${response.status})`);
  }
  return payload;
}

function MetricCard({ label, value, note, accent = "teal" }) {
  return (
    <article className={`metric-card metric-${accent}`}>
      <span className="metric-label">{label}</span>
      <strong className="metric-value">{value}</strong>
      {note && <span className="metric-note">{note}</span>}
    </article>
  );
}

function App() {
  const [runs, setRuns] = useState([]);
  const [runId, setRunId] = useState("");
  const [page, setPage] = useState("overview");
  const [loadingRuns, setLoadingRuns] = useState(true);
  const [apiError, setApiError] = useState("");
  const [file, setFile] = useState(null);
  const [analysisMode, setAnalysisMode] = useState("preview");
  const [busy, setBusy] = useState(false);
  const [result, setResult] = useState(null);
  const [predictError, setPredictError] = useState("");

  async function refreshRuns() {
    setLoadingRuns(true);
    setApiError("");
    try {
      const response = await fetch(`${API}/runs`);
      const data = await readResponse(response);
      setRuns(data.runs || []);
      setRunId((current) => current || data.runs?.[0]?.id || "");
    } catch (error) {
      setApiError(error.message || "Could not connect to the Python backend.");
    } finally {
      setLoadingRuns(false);
    }
  }

  useEffect(() => {
    refreshRuns();
  }, []);

  const selectedRun = useMemo(
    () => runs.find((run) => run.id === runId) || runs[0] || null,
    [runs, runId],
  );

  async function analyzeFile(event) {
    event.preventDefault();
    if (!file || !selectedRun) return;
    setBusy(true);
    setPredictError("");
    setResult(null);
    const form = new FormData();
    form.append("run_id", selectedRun.id);
    form.append("row_limit", analysisMode === "preview" ? "10000" : "0");
    form.append("file", file);
    try {
      const response = await fetch(`${API}/predict`, { method: "POST", body: form });
      setResult(await readResponse(response));
    } catch (error) {
      setPredictError(error.message || "Could not analyze this CSV.");
    } finally {
      setBusy(false);
    }
  }

  const metrics = selectedRun?.metrics || {};

  return (
    <div className="app-shell">
      <aside className="sidebar">
        <div className="brand-lockup">
          <div className="brand-mark" aria-hidden="true">⌑</div>
          <div>
            <div className="brand-name">ENHANCED IDS</div>
            <div className="brand-subtitle">Network traffic analysis</div>
          </div>
        </div>

        <div className="sidebar-label">WORKSPACE</div>
        <nav className="side-nav" aria-label="Main navigation">
          <button
            className={page === "overview" ? "nav-item active" : "nav-item"}
            onClick={() => setPage("overview")}
          >
            <span className="nav-icon">◫</span> Overview
          </button>
          <button
            className={page === "detect" ? "nav-item active" : "nav-item"}
            onClick={() => setPage("detect")}
          >
            <span className="nav-icon">⌕</span> Detect traffic
          </button>
        </nav>

        <div className="sidebar-spacer" />
        <div className="model-picker">
          <div className="sidebar-label">SAVED MODEL</div>
          {loadingRuns ? (
            <div className="small-muted">Loading saved runs…</div>
          ) : runs.length ? (
            <>
              <select value={selectedRun?.id || ""} onChange={(event) => setRunId(event.target.value)}>
                {runs.map((run) => <option value={run.id} key={run.id}>{run.id}</option>)}
              </select>
              <div className="model-status"><span className="status-dot" /> Model ready</div>
            </>
          ) : (
            <div className="small-muted">No saved model found</div>
          )}
          <button className="refresh-link" onClick={refreshRuns} disabled={loadingRuns}>
            ↻ Refresh saved models
          </button>
        </div>

        <div className="sidebar-footnote">Local project dashboard<br />CICIDS 2017 binary classifier</div>
      </aside>

      <main className="main-panel">
        <header className="topbar">
          <div className="breadcrumb">IDS PROJECT <span>/</span> {page === "overview" ? "OVERVIEW" : "DETECT TRAFFIC"}</div>
          <div className="local-badge"><span className="status-dot" /> Local model</div>
        </header>

        {apiError && (
          <section className="notice notice-error">
            <strong>Python backend is not responding.</strong>
            <span>{apiError}</span>
            <button onClick={refreshRuns}>Try again</button>
          </section>
        )}

        {loadingRuns && !runs.length ? (
          <div className="loading-panel"><div className="spinner" /> Loading your saved model…</div>
        ) : !selectedRun && !apiError ? (
          <section className="empty-state">
            <div className="empty-icon">◇</div>
            <h1>No trained model yet</h1>
            <p>Run the project training command first. Its saved model will appear here.</p>
          </section>
        ) : page === "overview" ? (
          <Overview run={selectedRun} onDetect={() => setPage("detect")} />
        ) : (
          <DetectPage
            selectedRun={selectedRun}
            file={file}
            setFile={(nextFile) => { setFile(nextFile); setResult(null); setPredictError(""); }}
            analysisMode={analysisMode}
            setAnalysisMode={setAnalysisMode}
            busy={busy}
            result={result}
            error={predictError}
            onSubmit={analyzeFile}
          />
        )}
      </main>
    </div>
  );
}

function Overview({ run, onDetect }) {
  const metrics = run?.metrics || {};
  return (
    <div className="content-wrap soc-overview">
      <section className="soc-page-heading">
        <div>
          <div className="eyebrow"><span className="status-dot" /> SECURITY OPERATIONS</div>
          <h1>Traffic overview</h1>
          <p>Review your model’s held-out results and inspect the signals behind its predictions.</p>
        </div>
        <button className="primary-button" onClick={onDetect}>Analyze a CSV <span>→</span></button>
      </section>

      <section className="soc-runbar" aria-label="Current saved model run">
        <span className="soc-ready"><span className="status-dot" /> MODEL READY</span>
        <span className="run-pill">{run?.id || "No run selected"}</span>
        <span className="quiet-note">{number(run?.rows_used)} sampled flows</span>
        <span className="quiet-note">{number(run?.epochs_completed)} epochs</span>
      </section>

      <section className="metrics-grid soc-metrics" aria-label="Saved model test metrics">
        <MetricCard label="Test accuracy" value={percent(metrics.accuracy)} note="held-out test rows" />
        <MetricCard label="Anomaly recall" value={percent(metrics.recall)} note="attacks detected" accent="amber" />
        <MetricCard label="Selected features" value={number(run?.features_used)} note="from 78 input features" accent="blue" />
      </section>
      <div className="soc-secondary-metrics">
        <span>Precision <strong>{percent(metrics.precision)}</strong></span>
        <span>F1 score <strong>{percent(metrics.f1)}</strong></span>
        <span>Model <strong>CNN-BiGRU-attention</strong></span>
      </div>

      <section className="section-heading soc-section-heading">
        <div><span className="eyebrow muted">HELD-OUT MODEL CHECK</span><h2>Detection quality and feature signals</h2></div>
        <span className="quiet-note">Normal vs Anomaly</span>
      </section>
      <section className="chart-grid soc-chart-grid">
        <ImageCard runId={run?.id} image="confusion_matrix.png" title="Test-set confusion matrix" subtitle="Correct and incorrect predictions on held-out rows" />
        <ImageCard runId={run?.id} image="shap_summary.png" title="Top SHAP signals" subtitle="Global feature importance for the saved model" />
      </section>

      <details className="soc-details">
        <summary>Open training diagnostics and selected features</summary>
        <div className="soc-details-content">
          <ImageCard runId={run?.id} image="training_curves.png" title="Training diagnostics" subtitle="Training and validation accuracy/loss" wide />
          <section className="feature-panel">
            <div><span className="eyebrow muted">MVO FEATURE SELECTION</span><h2>Features used by this run</h2></div>
            <div className="feature-chips">
              {(run?.selected_features || []).map((feature) => <span key={feature}>{feature}</span>)}
            </div>
          </section>
        </div>
      </details>
      <footer className="page-footer">ENHANCED IDS <span>•</span> Local benchmark dashboard</footer>
    </div>
  );
}

function ImageCard({ runId, image, title, subtitle, wide = false }) {
  const [failed, setFailed] = useState(false);
  useEffect(() => setFailed(false), [runId, image]);
  const src = `${API}/runs/${encodeURIComponent(runId)}/image/${image}`;
  return (
    <article className={`image-card ${wide ? "image-card-wide" : ""}`}>
      <div className="image-card-heading"><div><h3>{title}</h3><p>{subtitle}</p></div><span className="image-dots">•••</span></div>
      {failed ? <div className="missing-image">No saved chart for this run.</div> : <img src={src} alt={title} onError={() => setFailed(true)} />}
    </article>
  );
}

function DetectPage({ selectedRun, file, setFile, analysisMode, setAnalysisMode, busy, result, error, onSubmit }) {
  const anomalyPercent = result?.rows_analyzed ? result.counts.anomaly / result.rows_analyzed : 0;
  return (
    <div className="content-wrap detect-wrap">
      <div className="page-intro">
        <span className="eyebrow muted">TRAFFIC INSPECTION</span>
        <h1>Detect unusual traffic.</h1>
        <p>Upload a CICIDS 2017 feature CSV and run it through your saved CNN-BiGRU-attention model.</p>
      </div>

      <form className="upload-layout" onSubmit={onSubmit}>
        <section className="upload-card">
          <div className="upload-header"><div className="upload-icon">↑</div><div><h2>Choose traffic data</h2><p>CSV format · CICIDS feature columns</p></div></div>
          <label className="drop-area">
            <input type="file" accept=".csv,text/csv" onChange={(event) => setFile(event.target.files?.[0] || null)} />
            <span className="file-icon">▤</span>
            <strong>{file ? file.name : "Select a CSV file"}</strong>
            <span>{file ? `${(file.size / 1024 / 1024).toFixed(2)} MB` : "Choose a file from your computer"}</span>
            <span className="browse-button">Browse files</span>
          </label>
          <div className="mode-label">ROWS TO ANALYZE</div>
          <div className="mode-switch">
            <button type="button" className={analysisMode === "preview" ? "mode-option selected" : "mode-option"} onClick={() => setAnalysisMode("preview")}>
              <strong>Quick preview</strong><span>First 10,000 rows</span>
            </button>
            <button type="button" className={analysisMode === "all" ? "mode-option selected" : "mode-option"} onClick={() => setAnalysisMode("all")}>
              <strong>Entire file</strong><span>Can take longer</span>
            </button>
          </div>
          {analysisMode === "all" && <div className="notice notice-warn">Large files can take several minutes and use more memory.</div>}
          <button className="primary-button analyze-button" type="submit" disabled={!file || !selectedRun || busy}>
            {busy ? <><span className="button-spinner" /> Analyzing traffic…</> : <>Analyze traffic <span>→</span></>}
          </button>
          <div className="model-footnote"><span className="status-dot" /> Model selected: {selectedRun?.id || "—"}</div>
        </section>

        <aside className="upload-help">
          <div className="help-icon">i</div>
          <h3>What will happen?</h3>
          <p>The model labels each flow as <b>Normal</b> or <b>Anomaly</b>, then shows counts and a downloadable CSV.</p>
          <div className="help-divider" />
          <h4>CSV with a Label column?</h4>
          <p>The label is excluded from prediction and used only to compare the output. Use rows kept separate from training for a meaningful accuracy score.</p>
          <div className="help-divider" />
          <div className="privacy-line"><span>✓</span> Runs on your local project</div>
        </aside>
      </form>

      {error && <div className="notice notice-error result-error"><strong>Could not analyze this CSV</strong><span>{error}</span></div>}
      {busy && <div className="loading-inline"><div className="spinner" /><span>Preparing features and running predictions. Large files can take a while.</span></div>}
      {result && (
        <section className="result-section">
          <div className="section-heading"><div><span className="eyebrow muted">ANALYSIS COMPLETE</span><h2>Prediction summary</h2></div><a className="download-button" href={result.download_url}>Download predictions <span>↓</span></a></div>
          {result.was_limited && <div className="notice notice-warn">This is a preview of up to 10,000 rows. Choose Entire file to analyze all rows.</div>}
          <div className="metrics-grid result-metrics">
            <MetricCard label="Flows checked" value={number(result.rows_analyzed)} note={result.filename} />
            <MetricCard label="Normal" value={number(result.counts.normal)} note="classified as normal" accent="blue" />
            <MetricCard label="Anomaly" value={number(result.counts.anomaly)} note={`${percent(anomalyPercent)} of analyzed flows`} accent="amber" />
            {result.evaluation && <MetricCard label="CSV-label accuracy" value={percent(result.evaluation.accuracy)} note="for these uploaded rows" accent="violet" />}
          </div>
          <div className="result-layout">
            <article className="result-card">
              <h3>Normal and anomaly split</h3>
              <div className="split-track"><span style={{ width: `${(1 - anomalyPercent) * 100}%` }} /><span style={{ width: `${anomalyPercent * 100}%` }} /></div>
              <div className="split-legend"><span><i className="legend-normal" /> Normal · {percent(1 - anomalyPercent)}</span><span><i className="legend-anomaly" /> Anomaly · {percent(anomalyPercent)}</span></div>
            </article>
            {result.evaluation && <article className="result-card"><h3>Evaluation metrics</h3><div className="evaluation-grid">
              <span>Precision <b>{percent(result.evaluation.precision)}</b></span>
              <span>Recall <b>{percent(result.evaluation.recall)}</b></span>
              <span>F1 score <b>{percent(result.evaluation.f1)}</b></span>
            </div>{result.confusion_matrix && <ConfusionMatrix matrix={result.confusion_matrix} />}</article>}
          </div>
          <article className="result-card table-card"><div className="image-card-heading"><div><h3>Prediction preview</h3><p>First {result.preview.length} rows from the output file</p></div></div>
            <div className="table-scroll"><table><thead><tr><th>Row</th><th>Prediction</th><th>Anomaly probability</th>{result.preview[0]?.actual_class && <th>Actual label</th>}</tr></thead>
              <tbody>{result.preview.map((item) => <tr key={item.row_number}><td>{number(item.row_number)}</td><td><span className={item.predicted_class === "Anomaly" ? "class-pill anomaly-pill" : "class-pill normal-pill"}>{item.predicted_class}</span></td><td>{percent(item.anomaly_probability)}</td>{item.actual_class && <td>{item.actual_class}</td>}</tr>)}</tbody>
            </table></div>
          </article>
        </section>
      )}
    </div>
  );
}

function ConfusionMatrix({ matrix }) {
  return (
    <div className="confusion-wrap"><div className="confusion-label">CONFUSION MATRIX</div>
      <table className="confusion-table"><thead><tr><th></th><th>Pred. Normal</th><th>Pred. Anomaly</th></tr></thead>
        <tbody><tr><th>Actual Normal</th><td>{number(matrix[0][0])}</td><td>{number(matrix[0][1])}</td></tr><tr><th>Actual Anomaly</th><td>{number(matrix[1][0])}</td><td>{number(matrix[1][1])}</td></tr></tbody>
      </table>
    </div>
  );
}

export default App;
