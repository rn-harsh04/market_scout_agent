import { useEffect, useState } from "react";

const API_BASE = (import.meta.env.VITE_API_BASE || "").replace(/\/$/, "");

const INDIAN_LOCATION_RE =
  /\b(india|bangalore|bengaluru|mumbai|delhi|ncr|hyderabad|pune|chennai|kolkata|gurgaon|gurugram|noida|ahmedabad|jaipur|kochi|chandigarh|indore|surat)\b/i;

function useIndianNumberFormat(currency, location, countryCode) {
  const curr = (currency || "").trim().toUpperCase();
  if (curr === "INR") return true;
  if (curr && curr !== "INR") return false;
  return (countryCode || "").toLowerCase() === "in" || INDIAN_LOCATION_RE.test(location || "");
}

function formatMoney(currency, value, location = "", countryCode = "") {
  if (value === null || value === undefined || Number.isNaN(Number(value))) {
    return "Insufficient data";
  }
  const locale = useIndianNumberFormat(currency, location, countryCode) ? "en-IN" : "en-US";
  return `${currency || "USD"} ${Math.round(Number(value)).toLocaleString(locale)}`;
}

function downloadFile(filename, content, mimeType) {
  const blob = new Blob([content], { type: mimeType });
  const url = URL.createObjectURL(blob);
  const anchor = document.createElement("a");
  anchor.href = url;
  anchor.download = filename;
  document.body.appendChild(anchor);
  anchor.click();
  anchor.remove();
  URL.revokeObjectURL(url);
}

function ConfidenceBadge({ level }) {
  const normalized = (level || "Low").toLowerCase();
  return <span className={`badge badge-${normalized}`}>{level || "Low"} Confidence</span>;
}

function PipelineStrip({ status, interruptType, loading }) {
  const steps = [
    { key: "intake", label: "1. Intake" },
    { key: "clarity", label: "2. Clarity Gate" },
    { key: "search", label: "3. Search & Broaden" },
    { key: "analyze", label: "4. Parallel Analysis" },
    { key: "brief", label: "5. Market Brief" },
  ];

  const getStepState = (key) => {
    if (status === "completed") return "done";
    if (status === "paused") {
      if (interruptType === "clarification") {
        if (key === "intake") return "done";
        if (key === "clarity") return "active";
        return "pending";
      }
      if (interruptType === "plan_review") {
        if (key === "intake" || key === "clarity") return "done";
        if (key === "search") return "active";
        return "pending";
      }
    }
    if (loading) {
      if (key === "intake") return "done";
      if (key === "clarity") return "active";
    }
    return "pending";
  };

  return (
    <div className="pipeline-strip" aria-label="Agent pipeline progress">
      {steps.map((step) => {
        const state = getStepState(step.key);
        return (
          <div key={step.key} className={`pipeline-step pipeline-${state}`}>
            <span className="pipeline-dot" />
            <span>{step.label}</span>
          </div>
        );
      })}
    </div>
  );
}

export default function App() {
  const [health, setHealth] = useState(null);
  const [healthError, setHealthError] = useState("");

  // Intake form state
  const [role, setRole] = useState("");
  const [location, setLocation] = useState("");
  const [seniority, setSeniority] = useState("");
  const [workMode, setWorkMode] = useState("");
  const [currency, setCurrency] = useState("");
  const [userId, setUserId] = useState("csm_default");
  const [approvePlanPause, setApprovePlanPause] = useState(false);

  // Active run state
  const [run, setRun] = useState(null);
  const [loading, setLoading] = useState(false);
  const [loadingLabel, setLoadingLabel] = useState("");
  const [error, setError] = useState("");

  // HITL resume form state
  const [clarAnswers, setClarAnswers] = useState([]);
  const [planDraft, setPlanDraft] = useState({
    canonical_role: "",
    title_variants: "",
    location_query: "",
    max_days_old: 30,
  });

  // Output view state
  const [activeTab, setActiveTab] = useState("brief");
  const [copiedJson, setCopiedJson] = useState(false);

  useEffect(() => {
    let cancelled = false;
    fetch(`${API_BASE}/api/health`)
      .then((res) => {
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        return res.json();
      })
      .then((data) => {
        if (!cancelled) {
          setHealth(data);
          setHealthError("");
        }
      })
      .catch((err) => {
        if (!cancelled) {
          setHealthError(`Backend unreachable (${err.message}). Start FastAPI on port 8000.`);
        }
      });
    return () => {
      cancelled = true;
    };
  }, []);

  const syncInterruptInputs = (runData) => {
    const intr = runData?.interrupt;
    if (!intr) return;
    if (intr.type === "clarification") {
      const qs = intr.questions || [];
      setClarAnswers(qs.map(() => ""));
    } else if (intr.type === "plan_review") {
      const plan = intr.search_plan || {};
      setPlanDraft({
        canonical_role: plan.canonical_role || "",
        title_variants: (plan.title_variants || []).join(", "),
        location_query: plan.location_query || "",
        max_days_old: plan.max_days_old || 30,
      });
    }
  };

  const applyPreset = (preset) => {
    setRole(preset.role);
    setLocation(preset.location);
    setSeniority(preset.seniority || "");
    setWorkMode(preset.workMode || "");
    setCurrency(preset.currency || "");
    setApprovePlanPause(Boolean(preset.approvePlanPause));
  };

  const handleReset = () => {
    setRun(null);
    setError("");
    setClarAnswers([]);
    setActiveTab("brief");
  };

  const handleStartRun = async (e) => {
    e.preventDefault();
    if (!role.trim() || !location.trim()) {
      setError("Please enter both a Role and a Location.");
      return;
    }
    setError("");
    setRun(null);
    setLoading(true);
    setLoadingLabel("Assessing request and scouting live job postings...");

    try {
      const res = await fetch(`${API_BASE}/api/runs`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          role: role.trim(),
          location: location.trim(),
          seniority: seniority || null,
          work_mode: workMode || null,
          currency: currency.trim() ? currency.trim().toUpperCase() : null,
          user_id: userId.trim() || "csm_default",
          approve_plan_pause: approvePlanPause,
        }),
      });
      const data = await res.json();
      if (!res.ok) {
        throw new Error(data.detail || `Request failed (${res.status})`);
      }
      setRun(data);
      syncInterruptInputs(data);
      setActiveTab("brief");
    } catch (err) {
      setError(err.message || "Failed to run Market Scout.");
    } finally {
      setLoading(false);
      setLoadingLabel("");
    }
  };

  const handleResumeClarification = async (e) => {
    e.preventDefault();
    if (!run?.thread_id) return;
    setError("");
    setLoading(true);
    setLoadingLabel("Resuming LangGraph workflow with your clarifications...");

    try {
      const res = await fetch(`${API_BASE}/api/runs/${run.thread_id}/resume`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ payload: { answers: clarAnswers } }),
      });
      const data = await res.json();
      if (!res.ok) {
        throw new Error(data.detail || `Resume failed (${res.status})`);
      }
      setRun(data);
      syncInterruptInputs(data);
    } catch (err) {
      setError(err.message || "Failed to resume run.");
    } finally {
      setLoading(false);
      setLoadingLabel("");
    }
  };

  const handleResumePlanReview = async (e) => {
    e.preventDefault();
    if (!run?.thread_id) return;
    setError("");
    setLoading(true);
    setLoadingLabel("Fetching postings and analysing market...");

    const variants = planDraft.title_variants
      .split(",")
      .map((item) => item.trim())
      .filter(Boolean);

    try {
      const res = await fetch(`${API_BASE}/api/runs/${run.thread_id}/resume`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          payload: {
            canonical_role: planDraft.canonical_role.trim(),
            title_variants: variants,
            location_query: planDraft.location_query.trim(),
            max_days_old: Number(planDraft.max_days_old) || 30,
          },
        }),
      });
      const data = await res.json();
      if (!res.ok) {
        throw new Error(data.detail || `Resume failed (${res.status})`);
      }
      setRun(data);
      syncInterruptInputs(data);
    } catch (err) {
      setError(err.message || "Failed to resume run.");
    } finally {
      setLoading(false);
      setLoadingLabel("");
    }
  };

  const handleCopyJson = async () => {
    if (!run?.brief) return;
    await navigator.clipboard.writeText(JSON.stringify(run.brief, null, 2));
    setCopiedJson(true);
    setTimeout(() => setCopiedJson(false), 1800);
  };

  const brief = run?.brief;
  const metrics = run?.computed_metrics;

  return (
    <div className="page-shell">
      <header className="topbar">
        <div>
          <p className="eyebrow">LangGraph Human-in-the-Loop Agent</p>
          <h1>Talent Market Scout</h1>
        </div>
        <div className="status-pills">
          {health ? (
            <>
              <span className="pill pill-neutral">Model: {health.model}</span>
              <span className={`pill ${health.gemini_configured ? "pill-ok" : "pill-warn"}`}>
                Gemini: {health.gemini_configured ? "Ready" : "Missing"}
              </span>
              <span className={`pill ${health.adzuna_configured ? "pill-ok" : "pill-warn"}`}>
                Adzuna: {health.adzuna_configured ? "Ready" : "Missing"}
              </span>
            </>
          ) : (
            <span className="pill pill-warn">Connecting to API...</span>
          )}
          {run && (
            <button type="button" className="btn-secondary" onClick={handleReset}>
              Reset Session
            </button>
          )}
        </div>
      </header>

      {healthError && <div className="alert alert-error">{healthError}</div>}

      <main className="main-content">
        <section className="card intake-card">
          <div className="card-header-row">
            <div>
              <h2>Hiring Request Intake</h2>
              <p className="muted">
                Enter a role and location. Ambiguous requests pause for clarification; clear
                requests run straight through.
              </p>
            </div>
            <div className="preset-row">
              <span className="preset-label">Quick examples:</span>
              <button
                type="button"
                className="chip"
                onClick={() =>
                  applyPreset({ role: "Data Analyst", location: "Bangalore", approvePlanPause: false })
                }
              >
                Data Analyst, Bangalore (Clear)
              </button>
              <button
                type="button"
                className="chip"
                onClick={() =>
                  applyPreset({ role: "Engineer", location: "Texas", approvePlanPause: false })
                }
              >
                Engineer, Texas (HITL Pause)
              </button>
              <button
                type="button"
                className="chip"
                onClick={() =>
                  applyPreset({
                    role: "Backend Python Engineer",
                    location: "London",
                    approvePlanPause: true,
                  })
                }
              >
                Python Engineer, London (Plan Review)
              </button>
            </div>
          </div>

          <form onSubmit={handleStartRun} className="form-grid">
            <label className="field">
              <span>Role *</span>
              <input
                type="text"
                value={role}
                onChange={(e) => setRole(e.target.value)}
                placeholder="e.g., Data Analyst or Engineer"
                required
              />
            </label>

            <label className="field">
              <span>Location *</span>
              <input
                type="text"
                value={location}
                onChange={(e) => setLocation(e.target.value)}
                placeholder="e.g., Bangalore or Texas"
                required
              />
            </label>

            <label className="field">
              <span>Seniority (optional)</span>
              <select value={seniority} onChange={(e) => setSeniority(e.target.value)}>
                <option value="">Any</option>
                <option value="Entry / Junior">Entry / Junior</option>
                <option value="Mid-level">Mid-level</option>
                <option value="Senior">Senior</option>
                <option value="Lead / Staff">Lead / Staff</option>
              </select>
            </label>

            <label className="field">
              <span>Work Mode (optional)</span>
              <select value={workMode} onChange={(e) => setWorkMode(e.target.value)}>
                <option value="">Any</option>
                <option value="Onsite">Onsite</option>
                <option value="Hybrid">Hybrid</option>
                <option value="Remote">Remote</option>
              </select>
            </label>

            <label className="field">
              <span>Currency (optional)</span>
              <input
                type="text"
                value={currency}
                onChange={(e) => setCurrency(e.target.value)}
                placeholder="Auto (or USD / INR / GBP)"
              />
            </label>

            <label className="field">
              <span>User Profile ID (Store memory)</span>
              <input
                type="text"
                value={userId}
                onChange={(e) => setUserId(e.target.value)}
                placeholder="csm_default"
              />
            </label>

            <div className="form-footer">
              <label className="checkbox-label">
                <input
                  type="checkbox"
                  checked={approvePlanPause}
                  onChange={(e) => setApprovePlanPause(e.target.checked)}
                />
                <span>Pause to review search plan before fetching</span>
              </label>

              <button type="submit" className="btn-primary" disabled={loading}>
                {loading ? "Scouting..." : "Scout Talent Market"}
              </button>
            </div>
          </form>
        </section>

        {(loading || run) && (
          <PipelineStrip
            status={run?.status}
            interruptType={run?.interrupt?.type}
            loading={loading}
          />
        )}

        {error && <div className="alert alert-error">{error}</div>}

        {loading && (
          <section className="card loading-card">
            <div className="spinner" />
            <div>
              <strong>Running Market Scout Graph</strong>
              <p className="muted">{loadingLabel}</p>
            </div>
          </section>
        )}

        {!loading && run?.status === "paused" && run.interrupt?.type === "clarification" && (
          <section className="card hitl-card">
            <div className="hitl-header">
              <span className="pill pill-warn">Human-in-the-Loop Pause</span>
              <h2>Clarification Needed</h2>
              <p className="muted">
                The agent detected ambiguity in <strong>{run.interrupt.role}</strong> in{" "}
                <strong>{run.interrupt.location}</strong>. Answer below (or type &quot;not
                sure&quot; to test fallback assumptions) to resume thread{" "}
                <code>{run.thread_id.slice(0, 8)}</code>.
              </p>
            </div>

            <form onSubmit={handleResumeClarification} className="hitl-form">
              {(run.interrupt.questions || []).map((question, idx) => (
                <label key={idx} className="field">
                  <span>
                    Q{idx + 1}: {question}
                  </span>
                  <input
                    type="text"
                    value={clarAnswers[idx] || ""}
                    onChange={(e) => {
                      const next = [...clarAnswers];
                      next[idx] = e.target.value;
                      setClarAnswers(next);
                    }}
                    placeholder="Enter clarification or 'not sure'..."
                  />
                </label>
              ))}
              <div className="hitl-actions">
                <button
                  type="button"
                  className="btn-secondary"
                  onClick={() =>
                    setClarAnswers((run.interrupt.questions || []).map(() => "not sure"))
                  }
                >
                  Fill &quot;not sure&quot;
                </button>
                <button type="submit" className="btn-primary">
                  Resume Market Scout
                </button>
              </div>
            </form>
          </section>
        )}

        {!loading && run?.status === "paused" && run.interrupt?.type === "plan_review" && (
          <section className="card hitl-card">
            <div className="hitl-header">
              <span className="pill pill-neutral">Human-in-the-Loop Pause</span>
              <h2>Review Proposed Search Plan</h2>
              <p className="muted">
                Inspect or adjust the Adzuna search parameters before fetching live postings.
              </p>
            </div>

            <form onSubmit={handleResumePlanReview} className="form-grid">
              <label className="field">
                <span>Canonical Role</span>
                <input
                  type="text"
                  value={planDraft.canonical_role}
                  onChange={(e) =>
                    setPlanDraft({ ...planDraft, canonical_role: e.target.value })
                  }
                />
              </label>

              <label className="field">
                <span>Title Variants (comma-separated)</span>
                <input
                  type="text"
                  value={planDraft.title_variants}
                  onChange={(e) =>
                    setPlanDraft({ ...planDraft, title_variants: e.target.value })
                  }
                />
              </label>

              <label className="field">
                <span>Location Query</span>
                <input
                  type="text"
                  value={planDraft.location_query}
                  onChange={(e) =>
                    setPlanDraft({ ...planDraft, location_query: e.target.value })
                  }
                />
              </label>

              <label className="field">
                <span>Max Days Old (1–90)</span>
                <input
                  type="number"
                  min="1"
                  max="90"
                  value={planDraft.max_days_old}
                  onChange={(e) =>
                    setPlanDraft({ ...planDraft, max_days_old: e.target.value })
                  }
                />
              </label>

              <div className="form-footer">
                <span className="muted">
                  Country code: <code>{run.interrupt.search_plan?.country_code || "us"}</code>
                </span>
                <button type="submit" className="btn-primary">
                  Approve &amp; Fetch Postings
                </button>
              </div>
            </form>
          </section>
        )}

        {!loading && run?.status === "completed" && brief && metrics && (
          <section className="results-section">
            <div className="kpi-grid">
              <div className="kpi-card">
                <span className="kpi-label">Hiring Outlook</span>
                <strong className="kpi-value">{brief.hiring_outlook?.rating || "N/A"}</strong>
                <span className="kpi-sub">{brief.hiring_outlook?.reason}</span>
              </div>

              <div className="kpi-card">
                <span className="kpi-label">Relevant Postings</span>
                <strong className="kpi-value">{metrics.relevant_count}</strong>
                <span className="kpi-sub">
                  of {metrics.total_deduped} deduplicated ({metrics.recent_30d_count} in 30d)
                </span>
              </div>

              <div className="kpi-card">
                <span className="kpi-label">Employer Pay Disclosed</span>
                <strong className="kpi-value">
                  {metrics.salary_disclosed_count} (
                  {Math.round((metrics.salary_disclosure_rate || 0) * 100)}%)
                </strong>
                <span className="kpi-sub">
                  <ConfidenceBadge level={metrics.pay_confidence} />
                </span>
              </div>

              <div className="kpi-card">
                <span className="kpi-label">Median Annual Pay</span>
                <strong className="kpi-value">
                  {formatMoney(
                    metrics.salary_currency,
                    metrics.salary_median,
                    brief.location,
                    run.search_plan?.country_code
                  )}
                </strong>
                <span className="kpi-sub">
                  {metrics.salary_p25 && metrics.salary_p75
                    ? `IQR: ${formatMoney(
                        metrics.salary_currency,
                        metrics.salary_p25,
                        brief.location,
                        run.search_plan?.country_code
                      )} – ${formatMoney(
                        metrics.salary_currency,
                        metrics.salary_p75,
                        brief.location,
                        run.search_plan?.country_code
                      )}`
                    : "Need ≥ 4 disclosures for stable band"}
                </span>
              </div>
            </div>

            <div className="card">
              <div className="tabs-header">
                <div className="tabs">
                  <button
                    type="button"
                    className={`tab ${activeTab === "brief" ? "tab-active" : ""}`}
                    onClick={() => setActiveTab("brief")}
                  >
                    Executive Brief
                  </button>
                  <button
                    type="button"
                    className={`tab ${activeTab === "metrics" ? "tab-active" : ""}`}
                    onClick={() => setActiveTab("metrics")}
                  >
                    Grounded Metrics &amp; Evidence
                  </button>
                  <button
                    type="button"
                    className={`tab ${activeTab === "json" ? "tab-active" : ""}`}
                    onClick={() => setActiveTab("json")}
                  >
                    Structured JSON
                  </button>
                </div>

                <div className="download-row">
                  <button
                    type="button"
                    className="btn-secondary"
                    onClick={() =>
                      downloadFile("market_brief.md", run.brief_markdown || "", "text/markdown")
                    }
                  >
                    Download .md
                  </button>
                  <button
                    type="button"
                    className="btn-secondary"
                    onClick={() =>
                      downloadFile(
                        "market_brief.json",
                        JSON.stringify(brief, null, 2),
                        "application/json"
                      )
                    }
                  >
                    Download .json
                  </button>
                </div>
              </div>

              {activeTab === "brief" && (
                <div className="brief-view">
                  <div className="brief-title-block">
                    <h2>
                      {brief.role_title} — {brief.location}
                    </h2>
                    <p className="summary-text">{brief.summary}</p>
                  </div>

                  <h3>Key Market Insights</h3>
                  <div className="insights-grid">
                    {(brief.insights || []).map((ins, i) => (
                      <article key={i} className="insight-card">
                        <div className="insight-top">
                          <span className="insight-cat">{ins.category}</span>
                          <ConfidenceBadge level={ins.confidence} />
                        </div>
                        <p className="insight-finding">{ins.finding}</p>
                        <p className="insight-meta">
                          Grounded in <strong>{ins.posting_count}</strong> posting(s) ·{" "}
                          {ins.confidence_rationale}
                        </p>
                      </article>
                    ))}
                  </div>

                  <h3>Recommendations</h3>
                  <div className="rec-grid">
                    <div className="rec-item">
                      <span className="kpi-label">Suggested Job Title</span>
                      <strong>{brief.recommendations?.suggested_job_title}</strong>
                    </div>
                    <div className="rec-item">
                      <span className="kpi-label">Recommended Salary Band</span>
                      <strong>{brief.recommendations?.salary_band}</strong>
                    </div>
                    <div className="rec-item">
                      <span className="kpi-label">Top Skills to Lead With</span>
                      <div className="skill-pills">
                        {(brief.recommendations?.top_skills_to_lead || []).map((sk) => (
                          <span key={sk} className="pill pill-neutral">
                            {sk}
                          </span>
                        ))}
                      </div>
                    </div>
                    <div className="rec-item">
                      <span className="kpi-label">Job Ad Copy Tip</span>
                      <p>{brief.recommendations?.ad_copy_tip}</p>
                    </div>
                  </div>

                  <h3>Run Notes &amp; Audit Trail</h3>
                  <div className="notes-box">
                    <p>
                      <strong>Postings fetched (deduped):</strong>{" "}
                      {brief.run_notes?.postings_fetched_deduped} |{" "}
                      <strong>Relevant analysed:</strong>{" "}
                      {brief.run_notes?.postings_analysed_relevant} |{" "}
                      <strong>Broadening retries:</strong>{" "}
                      {brief.run_notes?.broadening_retries_used}
                    </p>
                    {(brief.run_notes?.questions_asked || []).length > 0 && (
                      <div>
                        <strong>Clarifying Q&amp;A:</strong>
                        <ul>
                          {brief.run_notes.questions_asked.map((q, idx) => (
                            <li key={idx}>
                              {q} →{" "}
                              <em>{brief.run_notes.user_answers?.[idx] || "(no reply)"}</em>
                            </li>
                          ))}
                        </ul>
                      </div>
                    )}
                    {(brief.run_notes?.assumptions || []).length > 0 && (
                      <div>
                        <strong>Assumptions:</strong>
                        <ul>
                          {brief.run_notes.assumptions.map((a, idx) => (
                            <li key={idx}>{a}</li>
                          ))}
                        </ul>
                      </div>
                    )}
                    {(brief.run_notes?.data_limitations || []).length > 0 && (
                      <div>
                        <strong>Data Limitations:</strong>
                        <ul>
                          {brief.run_notes.data_limitations.map((lim, idx) => (
                            <li key={idx}>{lim}</li>
                          ))}
                        </ul>
                      </div>
                    )}
                  </div>
                </div>
              )}

              {activeTab === "metrics" && (
                <div className="metrics-view">
                  <div className="metrics-two-col">
                    <div>
                      <h3>Top Requested Skills (Once per Posting)</h3>
                      {(metrics.top_skills || []).length > 0 ? (
                        <div className="skill-bars">
                          {metrics.top_skills.map((item) => (
                            <div key={item.skill} className="skill-bar-row">
                              <div className="skill-bar-label">
                                <span>{item.skill}</span>
                                <span className="muted">
                                  {item.posting_count} ({item.share_pct}%)
                                </span>
                              </div>
                              <div className="bar-track">
                                <div
                                  className="bar-fill"
                                  style={{ width: `${Math.min(100, item.share_pct)}%` }}
                                />
                              </div>
                            </div>
                          ))}
                        </div>
                      ) : (
                        <p className="muted">No skills extracted from available snippets.</p>
                      )}
                    </div>

                    <div>
                      <h3>Top Hiring Employers</h3>
                      {(metrics.top_employers || []).length > 0 ? (
                        <table className="data-table">
                          <thead>
                            <tr>
                              <th>Employer</th>
                              <th>Postings</th>
                            </tr>
                          </thead>
                          <tbody>
                            {metrics.top_employers.map((emp) => (
                              <tr key={emp.company}>
                                <td>{emp.company}</td>
                                <td>{emp.count}</td>
                              </tr>
                            ))}
                          </tbody>
                        </table>
                      ) : (
                        <p className="muted">No named employers available.</p>
                      )}
                    </div>
                  </div>

                  <h3>Annualized Compensation Distribution ({metrics.salary_currency})</h3>
                  <table className="data-table">
                    <thead>
                      <tr>
                        <th>Min</th>
                        <th>25th Percentile</th>
                        <th>Median</th>
                        <th>75th Percentile</th>
                        <th>Max</th>
                      </tr>
                    </thead>
                    <tbody>
                      <tr>
                        <td>
                          {formatMoney(
                            metrics.salary_currency,
                            metrics.salary_min,
                            brief.location,
                            run.search_plan?.country_code
                          )}
                        </td>
                        <td>
                          {formatMoney(
                            metrics.salary_currency,
                            metrics.salary_p25,
                            brief.location,
                            run.search_plan?.country_code
                          )}
                        </td>
                        <td>
                          <strong>
                            {formatMoney(
                              metrics.salary_currency,
                              metrics.salary_median,
                              brief.location,
                              run.search_plan?.country_code
                            )}
                          </strong>
                        </td>
                        <td>
                          {formatMoney(
                            metrics.salary_currency,
                            metrics.salary_p75,
                            brief.location,
                            run.search_plan?.country_code
                          )}
                        </td>
                        <td>
                          {formatMoney(
                            metrics.salary_currency,
                            metrics.salary_max,
                            brief.location,
                            run.search_plan?.country_code
                          )}
                        </td>
                      </tr>
                    </tbody>
                  </table>
                </div>
              )}

              {activeTab === "json" && (
                <div className="json-view">
                  <div className="json-toolbar">
                    <span className="muted">Thread ID: {run.thread_id}</span>
                    <button type="button" className="btn-secondary" onClick={handleCopyJson}>
                      {copiedJson ? "Copied!" : "Copy JSON"}
                    </button>
                  </div>
                  <pre className="json-pre">{JSON.stringify(brief, null, 2)}</pre>
                </div>
              )}
            </div>
          </section>
        )}
      </main>
    </div>
  );
}
