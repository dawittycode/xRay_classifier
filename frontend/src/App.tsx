import React, { useCallback, useEffect, useMemo, useState } from "react";
import { api, ApiError, uploadDicom } from "./api";
import type { AuditEvent, Dataset, ImageRow, Job, Model, Study, StudyDetail, User } from "./types";

type Page = "dashboard" | "studies" | "datasets" | "build" | "validation" | "models" | "audit" | "settings";

const ROUTES = ["CERVICAL_AP", "CERVICAL_LATERAL", "THORACIC_AP", "THORACIC_LATERAL", "LUMBAR_AP", "LUMBAR_LATERAL", "SPINE_OTHER", "UNSUPPORTED"];
const LABELS = ["REFERENCE_NORMAL", "ABNORMAL_REVIEW", "UNSURE", "EXCLUDE"];

function errorText(error: unknown): string {
  return error instanceof Error ? error.message : "Request could not be completed.";
}

function DecisionBadge({ value }: { value: string | null }): React.JSX.Element {
  return <span className={`decision ${value === "PRIORITY_REVIEW" || value === "UNSUPPORTED_QC" ? "priority" : ""}`}>{value ?? "PENDING"}</span>;
}

function PageTitle({ eyebrow, title, children }: { eyebrow: string; title: string; children?: React.ReactNode }): React.JSX.Element {
  return <div className="page-title"><div><p className="eyebrow">{eyebrow}</p><h2>{title}</h2></div>{children}</div>;
}

function DashboardPage(): React.JSX.Element {
  const [data, setData] = useState<Record<string, unknown> | null>(null);
  const [error, setError] = useState<string | null>(null);
  useEffect(() => { void api<Record<string, unknown>>("/api/v1/dashboard").then(setData).catch((reason) => setError(errorText(reason))); }, []);
  if (error) return <div className="notice error">{error}</div>;
  if (!data) return <p className="empty">Loading dashboard…</p>;
  const coverage = data.route_coverage as string[];
  return <>
    <PageTitle eyebrow="OPERATIONS" title="Dashboard"><span className="subtle">All counts are local to this appliance.</span></PageTitle>
    <section className="cards">
      <article><span>Studies today</span><strong>{String(data.studies_received_today)}</strong></article>
      <article><span>Priority review</span><strong>{String(data.priority_review_count)}</strong></article>
      <article><span>Standard review</span><strong>{String(data.standard_review_count)}</strong></article>
      <article><span>Unsupported / QC</span><strong>{String(data.unsupported_qc_count)}</strong></article>
    </section>
    <section className="panel two-column">
      <div><p className="eyebrow">ACTIVE MODEL</p><h3>{String(data.active_model_version ?? "No active model")}</h3><p className="subtle">{String(data.active_model_status ?? "Inference fails safe until an authorised model is activated.")}</p></div>
      <div><p className="eyebrow">ROUTE COVERAGE</p><div className="chips">{coverage.length ? coverage.map((route) => <span className="chip" key={route}>{route}</span>) : <span className="subtle">No active route banks.</span>}</div></div>
    </section>
  </>;
}

function StudiesPage({ user }: { user: User }): React.JSX.Element {
  const [studies, setStudies] = useState<Study[]>([]);
  const [selected, setSelected] = useState<StudyDetail | null>(null);
  const [sortDescending, setSortDescending] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  const load = useCallback(() => { void api<Study[]>("/api/v1/studies").then(setStudies).catch((reason) => setError(errorText(reason))); }, []);
  useEffect(load, [load]);
  const openStudy = (id: string): void => { void api<StudyDetail>(`/api/v1/studies/${id}`).then(setSelected).catch((reason) => setError(errorText(reason))); };
  const refreshSelected = (): void => { if (selected) openStudy(selected.id); load(); };
  const mutate = (request: Promise<unknown>): void => { setBusy(true); setError(null); void request.then(refreshSelected).catch((reason) => setError(errorText(reason))).finally(() => setBusy(false)); };
  const ordered = useMemo(() => [...studies].sort((a, b) => (sortDescending ? -1 : 1) * a.received_at.localeCompare(b.received_at)), [studies, sortDescending]);
  const canLabel = user.role === "ADMIN" || user.role === "RADIOLOGIST";

  return <>
    <PageTitle eyebrow="INBOX" title="Studies">
      {(user.role === "ADMIN" || user.role === "RADIOLOGIST") && <label className="file-action">Import synthetic/research DICOM<input type="file" accept=".dcm,application/dicom" onChange={(event) => { const file = event.target.files?.[0]; if (file) mutate(uploadDicom(file)); event.target.value = ""; }} /></label>}
    </PageTitle>
    {error && <div className="notice error">{error}</div>}
    <section className="panel table-wrap"><table><thead><tr><th><button className="sort" onClick={() => setSortDescending((value) => !value)}>Received {sortDescending ? "↓" : "↑"}</button></th><th>Routes</th><th>Images</th><th>Priority</th><th>Decision</th><th>Model</th></tr></thead><tbody>{ordered.map((study) => <tr className="clickable" key={study.id} onClick={() => openStudy(study.id)}><td>{new Date(study.received_at).toLocaleString()}</td><td>{study.routes.join(", ") || "—"}</td><td>{study.image_count}</td><td>{study.priority_score == null ? "—" : study.priority_score.toFixed(1)}</td><td><DecisionBadge value={study.decision} /></td><td>{study.model_version ?? "—"}</td></tr>)}</tbody></table>{ordered.length === 0 && <p className="empty">No local studies are available. Import a synthetic fixture or send one by C-STORE.</p>}</section>
    {selected && <section className="panel detail"><PageTitle eyebrow="STUDY DETAIL" title={selected.study_id.slice(0, 16)}><button className="secondary" disabled={busy} onClick={() => mutate(api(`/api/v1/inference/study/${selected.id}`, { method: "POST" }))}>Run prioritisation</button></PageTitle><div className="detail-summary"><span>Received {new Date(selected.received_at).toLocaleString()}</span><DecisionBadge value={selected.decision} /><span>Score {selected.priority_score?.toFixed(1) ?? "—"}</span></div><div className="image-grid">{selected.images.map((image) => <article className="image-card" key={image.id}>{image.preview_url ? <img src={image.preview_url} alt={`Derived preview for ${image.route}`} /> : <div className="preview-missing">Preview unavailable</div>}<div className="image-meta"><strong>{image.route}</strong><span>{image.qc_status}</span><span>Current label: {image.label ?? "UNLABELLED"}</span></div>{canLabel && <><div className="button-row">{LABELS.map((label) => <button className="compact" disabled={busy} key={label} onClick={() => mutate(api(`/api/v1/images/${image.id}/labels`, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ label }) }))}>{label.replaceAll("_", " ")}</button>)}</div><label className="field compact-field">Correct route<select value={image.route} onChange={(event) => mutate(api(`/api/v1/images/${image.id}/route`, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ route: event.target.value }) }))}>{ROUTES.map((route) => <option key={route}>{route}</option>)}</select></label></>}</article>)}</div>{selected.results.length > 0 && <div className="result-list"><h3>Prioritisation results</h3>{selected.results.map((result, index) => <div className="result-row" key={`${result.created_at}-${index}`}><span>{result.route}</span><strong>{result.priority_score.toFixed(1)}</strong><DecisionBadge value={result.decision} /><span className="subtle">{result.explanation.basis?.replaceAll("_", " ")}</span></div>)}</div>}</section>}
  </>;
}

function DatasetsPage({ user }: { user: User }): React.JSX.Element {
  const [datasets, setDatasets] = useState<Dataset[]>([]);
  const [images, setImages] = useState<ImageRow[]>([]);
  const [selected, setSelected] = useState<Dataset | null>(null);
  const [name, setName] = useState("");
  const [purpose, setPurpose] = useState("REFERENCE_TRAIN");
  const [imageId, setImageId] = useState("");
  const [candidateRoute, setCandidateRoute] = useState("CERVICAL_AP");
  const [candidateIds, setCandidateIds] = useState<Set<string>>(new Set());
  const [error, setError] = useState<string | null>(null);
  const editable = user.role !== "AUDITOR";
  const load = useCallback(() => { void Promise.all([api<Dataset[]>("/api/v1/datasets"), api<ImageRow[]>("/api/v1/images")]).then(([data, imageRows]) => { setDatasets(data); setImages(imageRows); }).catch((reason) => setError(errorText(reason))); }, []);
  useEffect(load, [load]);
  const open = (id: string): void => { void api<Dataset>(`/api/v1/datasets/${id}`).then((data) => { setSelected(data); setImageId(""); }).catch((reason) => setError(errorText(reason))); };
  const done = (request: Promise<unknown>, reopen = true): void => { setError(null); void request.then(() => { load(); if (reopen && selected) open(selected.id); }).catch((reason) => setError(errorText(reason))); };
  const memberIds = new Set(selected?.members?.map((member) => member.image_id) ?? []);
  const available = images.filter((image) => !memberIds.has(image.id)).sort((left, right) => Number(candidateIds.has(right.id)) - Number(candidateIds.has(left.id)));
  const split = purpose === "VALIDATION" ? "validation" : purpose === "CALIBRATION" ? "calibration" : "train";
  return <>
    <PageTitle eyebrow="DATA GOVERNANCE" title="Datasets"><span className="subtle">Frozen membership is immutable and validation leakage is blocked.</span></PageTitle>
    {error && <div className="notice error">{error}</div>}
    {editable && <form className="panel inline-form" onSubmit={(event) => { event.preventDefault(); done(api("/api/v1/datasets", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ name, purpose }) }), false); setName(""); }}><label className="field">Dataset name<input value={name} onChange={(event) => setName(event.target.value)} required /></label><label className="field">Purpose<select value={purpose} onChange={(event) => setPurpose(event.target.value)}><option>REFERENCE_TRAIN</option><option>CALIBRATION</option><option>VALIDATION</option><option>PUBLIC_BOOTSTRAP</option></select></label><button type="submit">Create dataset</button></form>}
    <section className="dataset-layout"><div className="panel dataset-list">{datasets.map((dataset) => <button className={`dataset-item ${selected?.id === dataset.id ? "selected" : ""}`} key={dataset.id} onClick={() => open(dataset.id)}><span><strong>{dataset.name}</strong><small>{dataset.purpose}</small></span><span><b>{dataset.member_count}</b><small>{dataset.frozen ? "FROZEN" : "DRAFT"}</small></span></button>)}{datasets.length === 0 && <p className="empty">No datasets created.</p>}</div>{selected && <section className="panel dataset-detail"><PageTitle eyebrow={selected.purpose} title={selected.name}><span className={`state ${selected.frozen ? "locked" : ""}`}>{selected.frozen ? "FROZEN" : "DRAFT"}</span></PageTitle><div className="readiness-grid">{Object.entries(selected.readiness).map(([route, value]) => <div key={route}><strong>{route}</strong><span>{value.reference_count} references</span><small>{value.level.replaceAll("_", " ")}</small></div>)}{Object.keys(selected.readiness).length === 0 && <p className="subtle">No confirmed reference images in this dataset.</p>}</div>{editable && !selected.frozen && selected.purpose === "REFERENCE_TRAIN" && <div className="candidate-tools"><label className="field">Reference diversity route<select value={candidateRoute} onChange={(event) => setCandidateRoute(event.target.value)}>{ROUTES.slice(0, 6).map((route) => <option key={route}>{route}</option>)}</select></label><button className="secondary" onClick={() => { void api<{ candidates: Array<{ image_id: string }> }>(`/api/v1/datasets/diversity-candidates?route=${candidateRoute}&limit=16`).then((value) => setCandidateIds(new Set(value.candidates.map((candidate) => candidate.image_id)))).catch((reason) => setError(errorText(reason))); }}>Rank diverse candidates</button><span className="subtle">Candidates are never auto-labelled; a radiologist must review them.</span></div>}{editable && !selected.frozen && <form className="add-member" onSubmit={(event) => { event.preventDefault(); if (imageId) done(api(`/api/v1/datasets/${selected.id}/members`, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ image_id: imageId, split }) })); }}><label className="field">Add labelled image<select value={imageId} onChange={(event) => setImageId(event.target.value)} required><option value="">Select image</option>{available.map((image) => <option value={image.id} key={image.id}>{candidateIds.has(image.id) ? "DIVERSE CANDIDATE · " : ""}{image.route} · {image.label ?? "UNLABELLED"} · {image.pseudo_instance_id.slice(0, 10)}</option>)}</select></label><button type="submit">Add member</button></form>}<div className="table-wrap"><table><thead><tr><th>Route</th><th>Label</th><th>Split</th><th>QC</th><th /></tr></thead><tbody>{selected.members?.map((member) => <tr key={member.id}><td>{member.route}</td><td>{member.label ?? "UNLABELLED"}</td><td>{member.split}</td><td>{member.qc_status}</td><td>{editable && !selected.frozen && <button className="text-action" onClick={() => done(api(`/api/v1/datasets/${selected.id}/members/${member.id}`, { method: "DELETE" }))}>Remove</button>}</td></tr>)}</tbody></table></div>{editable && <div className="button-row footer-actions">{!selected.frozen && <button onClick={() => { if (window.confirm("Freeze this dataset? Membership cannot be changed afterwards.")) done(api(`/api/v1/datasets/${selected.id}/freeze`, { method: "POST" })); }}>Freeze dataset</button>}{selected.frozen && <button className="secondary" onClick={() => done(api(`/api/v1/datasets/${selected.id}/clone`, { method: "POST" }), false)}>Clone dataset</button>}</div>}</section>}</section>
  </>;
}

function JobsPanel({ type }: { type: string }): React.JSX.Element {
  const [jobs, setJobs] = useState<Job[]>([]);
  useEffect(() => { const load = (): void => { void api<Job[]>("/api/v1/jobs").then((rows) => setJobs(rows.filter((job) => job.type === type))); }; load(); const timer = window.setInterval(load, 2000); return () => window.clearInterval(timer); }, [type]);
  return <div className="job-list">{jobs.slice(0, 6).map((job) => <div className="job-row" key={job.id}><span className="mono">{job.id.slice(0, 8)}</span><span>{job.status}</span><span className="subtle">{job.safe_error_message ?? job.error ?? (job.progress?.percent != null ? `${String(job.progress.percent)}%` : "")}</span></div>)}</div>;
}

function BuildPage(): React.JSX.Element {
  const [datasets, setDatasets] = useState<Dataset[]>([]);
  const [datasetId, setDatasetId] = useState("");
  const [calibrationDatasetId, setCalibrationDatasetId] = useState("");
  const [version, setVersion] = useState("0.1.0-local");
  const [message, setMessage] = useState<string | null>(null);
  useEffect(() => { void api<Dataset[]>("/api/v1/datasets").then((rows) => setDatasets(rows.filter((row) => row.frozen))); }, []);
  const selected = datasets.find((dataset) => dataset.id === datasetId);
  return <><PageTitle eyebrow="REFERENCE BANK CONSTRUCTION" title="Build local model"><span className="subtle">Frozen DINOv2 features; no end-to-end supervised fine-tuning.</span></PageTitle>{message && <div className="notice">{message}</div>}<section className="panel wizard"><ol className="steps"><li className="active">Choose reference dataset</li><li>Review readiness</li><li>Build route banks</li><li>Validate</li></ol><form onSubmit={(event) => { event.preventDefault(); const parameters: Record<string, string> = { reference_dataset_id: datasetId, semantic_version: version }; if (calibrationDatasetId) parameters.calibration_dataset_id = calibrationDatasetId; void api<{ id: string }>("/api/v1/jobs", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ type: "MODEL_BUILD", parameters }) }).then((job) => setMessage(`Model build queued as ${job.id.slice(0, 8)}.`)).catch((reason) => setMessage(errorText(reason))); }}><label className="field">Frozen reference dataset<select value={datasetId} onChange={(event) => setDatasetId(event.target.value)} required><option value="">Select dataset</option>{datasets.filter((dataset) => dataset.purpose === "REFERENCE_TRAIN").map((dataset) => <option value={dataset.id} key={dataset.id}>{dataset.name} · {dataset.member_count} images</option>)}</select></label>{selected && <div className="readiness-grid">{Object.entries(selected.readiness).map(([route, readiness]) => <div key={route}><strong>{route}</strong><span>{readiness.reference_count}</span><small>{readiness.level.replaceAll("_", " ")}</small></div>)}</div>}<label className="field">Optional calibration dataset<select value={calibrationDatasetId} onChange={(event) => setCalibrationDatasetId(event.target.value)}><option value="">No labelled calibration</option>{datasets.filter((dataset) => dataset.purpose === "CALIBRATION").map((dataset) => <option value={dataset.id} key={dataset.id}>{dataset.name} · {dataset.member_count} images</option>)}</select></label><label className="field">Semantic version<input value={version} onChange={(event) => setVersion(event.target.value)} pattern="[A-Za-z0-9._-]+" required /></label><details><summary>Advanced configuration</summary><p className="subtle">Default: final-layer patch tokens, top 1% mean aggregation, deterministic seed 7, route-specific banks, patch/global weights 0.75/0.25.</p></details><button type="submit">Build local model</button></form></section><section className="panel"><PageTitle eyebrow="WORKER QUEUE" title="Model build jobs" /><JobsPanel type="MODEL_BUILD" /></section></>;
}

function ValidationPage(): React.JSX.Element {
  const [models, setModels] = useState<Model[]>([]);
  const [datasets, setDatasets] = useState<Dataset[]>([]);
  const [modelId, setModelId] = useState("");
  const [datasetId, setDatasetId] = useState("");
  const [message, setMessage] = useState<string | null>(null);
  useEffect(() => { void Promise.all([api<Model[]>("/api/v1/models"), api<Dataset[]>("/api/v1/datasets")]).then(([modelRows, datasetRows]) => { setModels(modelRows.filter((model) => model.status !== "RETIRED")); setDatasets(datasetRows.filter((dataset) => dataset.frozen && dataset.purpose === "VALIDATION")); }); }, []);
  const selected = models.find((model) => model.id === modelId);
  const metrics = selected?.metrics ?? {};
  return <><PageTitle eyebrow="HELD-OUT EVIDENCE" title="Validation"><span className="warning-text">Small datasets do not establish clinical safety.</span></PageTitle>{message && <div className="notice">{message}</div>}<section className="panel"><form className="inline-form" onSubmit={(event) => { event.preventDefault(); void api<{ id: string }>("/api/v1/jobs", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ type: "VALIDATION", parameters: { model_id: modelId, validation_dataset_id: datasetId } }) }).then((job) => setMessage(`Validation queued as ${job.id.slice(0, 8)}.`)).catch((reason) => setMessage(errorText(reason))); }}><label className="field">Model<select value={modelId} onChange={(event) => setModelId(event.target.value)} required><option value="">Select model</option>{models.map((model) => <option value={model.id} key={model.id}>{model.version} · {model.status}</option>)}</select></label><label className="field">Frozen validation dataset<select value={datasetId} onChange={(event) => setDatasetId(event.target.value)} required><option value="">Select dataset</option>{datasets.map((dataset) => <option value={dataset.id} key={dataset.id}>{dataset.name} · {dataset.member_count} images</option>)}</select></label><button type="submit">Run validation</button></form></section>{selected && Object.keys(metrics).length > 0 && <section className="panel"><PageTitle eyebrow="LATEST REPORT" title={selected.version}>{metrics.small_sample_warning === true && <span className="state warning">SMALL SAMPLE</span>}</PageTitle><div className="metric-grid">{["sensitivity", "specificity", "roc_auc", "pr_auc", "false_negative_count", "false_positive_count"].map((key) => <div key={key}><span>{key.replaceAll("_", " ")}</span><strong>{typeof metrics[key] === "number" ? Number(metrics[key]).toFixed(key.includes("count") ? 0 : 3) : "—"}</strong></div>)}</div>{Array.isArray(metrics.confusion_matrix) && <pre className="matrix">Confusion matrix {JSON.stringify(metrics.confusion_matrix)}</pre>}</section>}<section className="panel"><PageTitle eyebrow="WORKER QUEUE" title="Validation jobs" /><JobsPanel type="VALIDATION" /></section></>;
}

function ModelsPage({ user }: { user: User }): React.JSX.Element {
  const [models, setModels] = useState<Model[]>([]);
  const [error, setError] = useState<string | null>(null);
  const load = useCallback(() => { void api<Model[]>("/api/v1/models").then(setModels).catch((reason) => setError(errorText(reason))); }, []);
  useEffect(load, [load]);
  const action = (path: string): void => { setError(null); void api(path, { method: "POST" }).then(load).catch((reason) => setError(errorText(reason))); };
  return <><PageTitle eyebrow="MODEL GOVERNANCE" title="Models"><span className="subtle">Only an authorised locked or visibly research model can be activated.</span></PageTitle>{error && <div className="notice error">{error}</div>}<section className="model-grid">{models.map((model) => <article className="model-card" key={model.id}><div className="model-heading"><div><p className="eyebrow">{model.backbone_id}</p><h3>{model.version}</h3></div>{model.active && <span className="state locked">ACTIVE</span>}</div><p><span className="state">{model.status}</span></p><div className="chips">{Object.keys(model.thresholds).map((route) => <span className="chip" key={route}>{route}</span>)}</div><p className="subtle">Validation sample: {String(model.metrics.sample_size ?? "not run")}</p><div className="button-row">{user.role === "ADMIN" && model.status === "DRAFT" && <button onClick={() => action(`/api/v1/models/${model.id}/lock`)}>Evaluate lock gates</button>}{user.role === "ADMIN" && ["LOCKED", "VALIDATED_RESEARCH"].includes(model.status) && !model.active && <button onClick={() => action(`/api/v1/models/${model.id}/activate`)}>Activate</button>}{user.role === "ADMIN" && model.status !== "RETIRED" && <button className="secondary" onClick={() => action(`/api/v1/models/${model.id}/retire`)}>Retire</button>}{(user.role === "ADMIN" || user.role === "AUDITOR") && <a className="button secondary" href={`/api/v1/models/${model.id}/export`}>Export</a>}</div></article>)}{models.length === 0 && <section className="panel empty">No model bundles have been built.</section>}</section></>;
}

function AuditPage(): React.JSX.Element {
  const [events, setEvents] = useState<AuditEvent[]>([]);
  const [verification, setVerification] = useState<boolean | null>(null);
  const [filter, setFilter] = useState("");
  useEffect(() => { void api<AuditEvent[]>(`/api/v1/audit${filter ? `?event_type=${encodeURIComponent(filter)}` : ""}`).then(setEvents); }, [filter]);
  return <><PageTitle eyebrow="TAMPER-EVIDENT GOVERNANCE" title="Audit"><button className="secondary" onClick={() => { void api<{ valid: boolean }>("/api/v1/audit/verify").then((value) => setVerification(value.valid)); }}>Verify audit chain</button></PageTitle>{verification != null && <div className={`notice ${verification ? "success" : "error"}`}>{verification ? "Audit hash chain verified." : "Audit hash chain verification failed."}</div>}<section className="panel"><label className="field filter-field">Event type filter<input value={filter} onChange={(event) => setFilter(event.target.value.toUpperCase())} placeholder="e.g. MODEL_ACTIVATED" /></label><div className="audit-list">{events.map((event) => <div className="audit-row" key={event.sequence}><span className="sequence">#{event.sequence}</span><div><strong>{event.event_type}</strong><small>{event.entity_type} · {event.entity_id.slice(0, 16)}</small></div><time>{new Date(event.occurred_at).toLocaleString()}</time><code>{event.event_hash.slice(0, 14)}…</code></div>)}</div></section></>;
}

function SettingsPage(): React.JSX.Element {
  const [settings, setSettings] = useState<Record<string, unknown> | null>(null);
  const [users, setUsers] = useState<Array<{ id: string; username: string; role: string; active: boolean }>>([]);
  const [message, setMessage] = useState<string | null>(null);
  const [settingKey, setSettingKey] = useState("dicom_ae_title");
  const load = useCallback(() => { void Promise.all([api<Record<string, unknown>>("/api/v1/settings"), api<Array<{ id: string; username: string; role: string; active: boolean }>>("/api/v1/users")]).then(([configuration, accounts]) => { setSettings(configuration); setUsers(accounts); }); }, []);
  useEffect(load, [load]);
  return <><PageTitle eyebrow="LOCAL CONFIGURATION" title="Settings"><span className="subtle">No Internet telemetry or runtime model downloads.</span></PageTitle>{message && <div className="notice">{message}</div>}<section className="settings-grid"><div className="panel"><h3>Runtime</h3>{settings && Object.entries(settings).map(([key, value]) => <div className="setting-row" key={key}><span>{key.replaceAll("_", " ")}</span><strong>{Array.isArray(value) ? value.join(", ") || "—" : String(value)}</strong></div>)}<details className="create-user"><summary>Change approved setting</summary><form onSubmit={(event) => { event.preventDefault(); const form = new FormData(event.currentTarget); void api<{ effect: string }>(`/api/v1/settings/${settingKey}`, { method: "PUT", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ value: form.get("value") }) }).then((result) => { setMessage(result.effect === "restart_required" ? "Setting saved; restart the affected service to apply it." : "Setting saved and applied."); load(); }).catch((reason) => setMessage(errorText(reason))); }}><label className="field">Setting<select value={settingKey} onChange={(event) => setSettingKey(event.target.value)}><option>dicom_ae_title</option><option>dicom_bind_port</option><option>allowed_calling_ae_titles</option><option>max_upload_bytes</option><option>session_ttl_seconds</option><option>route_confidence_threshold</option></select></label><label className="field">Value<input name="value" required /></label><button type="submit">Save setting</button></form></details></div><div className="panel"><h3>Local users</h3>{users.map((account) => <div className="setting-row" key={account.id}><span>{account.username}</span><strong>{account.role}</strong></div>)}<details className="create-user"><summary>Create account</summary><form onSubmit={(event) => { event.preventDefault(); const form = new FormData(event.currentTarget); void api("/api/v1/users", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(Object.fromEntries(form)) }).then(() => { setMessage("Local account created."); load(); event.currentTarget.reset(); }).catch((reason) => setMessage(errorText(reason))); }}><label className="field">Username<input name="username" minLength={3} required /></label><label className="field">Password<input name="password" type="password" minLength={12} required /></label><label className="field">Role<select name="role"><option>RADIOLOGIST</option><option>ML_OPERATOR</option><option>AUDITOR</option><option>ADMIN</option></select></label><button type="submit">Create account</button></form></details></div></section></>;
}

function Workspace({ user, onLogout }: { user: User; onLogout: () => void }): React.JSX.Element {
  const initial = window.location.hash.replace("#", "") as Page;
  const [page, setPage] = useState<Page>(["dashboard", "studies", "datasets", "build", "validation", "models", "audit", "settings"].includes(initial) ? initial : "dashboard");
  useEffect(() => { const changed = (): void => { const next = window.location.hash.replace("#", "") as Page; if (next) { setPage(next); window.scrollTo({ top: 0, behavior: "auto" }); } }; window.addEventListener("hashchange", changed); return () => window.removeEventListener("hashchange", changed); }, []);
  const navigation: Array<[Page, string, boolean, string]> = [
    ["dashboard", "Dashboard", true, "DB"], ["studies", "Inbox / Studies", true, "IN"], ["datasets", "Datasets", true, "DS"],
    ["build", "Build Model", user.role === "ADMIN" || user.role === "ML_OPERATOR", "BM"], ["validation", "Validation", user.role === "ADMIN" || user.role === "ML_OPERATOR", "VA"],
    ["models", "Models", true, "MO"], ["audit", "Audit", user.role === "ADMIN" || user.role === "AUDITOR", "AU"], ["settings", "Settings", user.role === "ADMIN", "ST"],
  ];
  return <main className="workspace-shell"><aside className="sidebar"><div className="sidebar-brand"><span className="brand-mark">ST</span><div><p className="eyebrow">LOCAL OPERATIONS</p><h1>Spine Triage AI</h1></div></div><p className="sidebar-label">Workspace</p><nav className="sidebar-nav" aria-label="Primary navigation">{navigation.filter(([, , visible]) => visible).map(([target, label, , marker]) => <a className={page === target ? "active" : ""} href={`#${target}`} key={target}><span className="nav-marker" aria-hidden="true">{marker}</span><span>{label}</span></a>)}</nav><div className="sidebar-session"><div className="account-mark" aria-hidden="true">{user.username.slice(0, 1).toUpperCase()}</div><div><strong>{user.username}</strong><small>{user.role}</small></div><button className="text-action" onClick={() => { void api("/api/v1/auth/logout", { method: "POST" }).finally(onLogout); }}>Sign out</button></div></aside><section className="workspace-main"><header className="workspace-header"><div><p className="eyebrow">PRIORITISATION WORKSPACE</p><p className="workspace-intro">Human review remains required for every study.</p></div><span className="badge status-badge"><span className="status-dot" />No external telemetry</span></header><div className="page-content">{page === "dashboard" && <DashboardPage />}{page === "studies" && <StudiesPage user={user} />}{page === "datasets" && <DatasetsPage user={user} />}{page === "build" && <BuildPage />}{page === "validation" && <ValidationPage />}{page === "models" && <ModelsPage user={user} />}{page === "audit" && <AuditPage />}{page === "settings" && <SettingsPage />}</div><footer>This appliance supports worklist prioritisation only. Every study remains subject to human review.</footer></section></main>;
}

export default function App(): React.JSX.Element {
  const [user, setUser] = useState<User | null>(null);
  const [checking, setChecking] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [submitting, setSubmitting] = useState(false);
  useEffect(() => { void api<User>("/api/v1/auth/me").then(setUser).catch(() => setUser(null)).finally(() => setChecking(false)); }, []);
  if (checking) return <main className="auth-shell"><section className="auth-card"><p className="eyebrow">LOCAL CLINICAL OPERATIONS</p><h1>Spine Triage AI</h1><p className="subtle">Checking the local session…</p></section></main>;
  if (!user) return <main className="auth-shell"><section className="auth-card"><p className="eyebrow">LOCAL CLINICAL OPERATIONS</p><h1>Spine Triage AI</h1><p className="subtle">Sign in to access locally stored studies.</p><form onSubmit={(event) => { event.preventDefault(); setSubmitting(true); setError(null); const form = new FormData(event.currentTarget); void api<User>("/api/v1/auth/login", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(Object.fromEntries(form)) }).then(setUser).catch((reason: unknown) => setError(reason instanceof ApiError && reason.status === 401 ? "Invalid credentials or sign-in rate limit reached." : errorText(reason))).finally(() => setSubmitting(false)); }}><label htmlFor="username">Username</label><input id="username" name="username" defaultValue={import.meta.env.DEV ? "admin" : ""} autoComplete="username" required /><label htmlFor="password">Password</label><input id="password" name="password" type="password" defaultValue={import.meta.env.DEV ? "admin" : ""} autoComplete="current-password" required />{error && <div className="notice error">{error}</div>}<button type="submit" disabled={submitting}>{submitting ? "Signing in…" : "Sign in"}</button></form>{import.meta.env.DEV && <p className="auth-note">Development account: <span className="mono">admin / admin</span>. Change it before using a shared environment.</p>}</section></main>;
  return <Workspace user={user} onLogout={() => setUser(null)} />;
}
