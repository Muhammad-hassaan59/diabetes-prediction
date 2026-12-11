import { useEffect, useRef, useState } from "react";
import {
  Activity,
  ArrowDownLeft,
  ArrowRight,
  BarChart3,
  Check,
  ChevronLeft,
  ChevronRight,
  CircleHelp,
  Database,
  FlaskConical,
  HeartPulse,
  Info,
  LoaderCircle,
  RotateCcw,
  ShieldCheck,
  Sparkles,
} from "lucide-react";
import { api, ApiError } from "./api";
import { Comparison, ContributionChart, Gauge, percent } from "./Charts";
import type { Answers, Feature, Metadata, Prediction } from "./types";

function displayValue(feature: Feature, value: number) {
  return (
    feature.options.find((o) => o.value === value)?.label ||
    `${value}${feature.unit ? ` ${feature.unit}` : ""}`
  );
}

function Result({
  result,
  metadata,
  stale,
  sample,
}: {
  result: Prediction;
  metadata: Metadata;
  stale: boolean;
  sample: boolean;
}) {
  return (
    <section
      id="results"
      className="results-section"
      aria-label="Model results"
    >
      <div className="section-heading">
        <div>
          <p className="eyebrow">02 / UNDERSTAND THE OUTPUT</p>
          <h2>Your model analysis</h2>
        </div>
        <span className="pill">
          <Check size={14} /> Analysis complete
        </span>
      </div>
      {stale && (
        <div role="status" className="notice warning">
          Answers have changed. These results are out of date; calculate again
          to update them.
        </div>
      )}
      {sample && (
        <p className="sample-note">
          <FlaskConical size={16} /> Illustrative sample profile — not your
          personal result.
        </p>
      )}
      <div className="result-grid">
        <div className="score-column">
          <article className="card score-card">
            <div className="card-heading">
              <span className="eyebrow">SOURCE-DATASET MODEL SCORE</span>
              <Activity size={18} />
            </div>
            <Gauge
              score={result.probability}
              threshold={result.threshold.value}
            />
            <div className="score-label">{result.prediction_label}</div>
            <p className="threshold-label">
              Saved decision threshold:{" "}
              <strong>{percent(result.threshold.value)}</strong>
            </p>
            <div className="score-rule">
              <span>Classification rule</span>
              <code>score ≥ threshold → class 1</code>
            </div>
            <p className="muted small">
              Class {result.prediction} under the publisher’s provisional binary
              recoding. This is not a diagnosis.
            </p>
            <div className="adjustment">
              <span>Population-adjusted score</span>
              <strong>
                {result.adjusted_probability === null
                  ? "Unavailable"
                  : percent(result.adjusted_probability)}
              </strong>
              <p>{result.adjustment.reason}</p>
            </div>
          </article>
          {result.input.Age >= 1 && result.input.Age <= 4 && (
            <p className="notice warning">
              ⚠ The model has low recall for the youngest age groups (18–39).
              Treat this result with extra caution.
            </p>
          )}
        </div>
        <article className="card explanation-card">
          <div className="card-heading">
            <div>
              <p className="eyebrow">WHY THE MODEL RESPONDED THIS WAY</p>
              <h3>Feature contributions</h3>
            </div>
            <BarChart3 size={20} />
          </div>
          <p className="muted small">
            These associations explain the{" "}
            <strong>
              uncalibrated Random Forest output (
              {percent(result.base_probability)})
            </strong>
            . Calibration then maps that output to the score shown alongside.
          </p>
          <div className="legend">
            <span>
              <i className="dot contribution-up" /> Increases model output
            </span>
            <span>
              <i className="dot contribution-down" /> Decreases model output
            </span>
          </div>
          <p className="notice contribution-info">
            <Info size={16} aria-hidden="true" />
            <span>
              Each bar shows how much that factor pushed the model's raw
              probability up (green) or down (red), in percentage points. Longer
              bar = stronger influence on this result.
            </span>
          </p>
          <ContributionChart result={result} />
          <p className="small formula">
            Base expectation {percent(result.explanation.expected_value)} +
            signed contributions = {percent(result.explanation.model_output)}.
          </p>
          <details>
            <summary>
              View all {result.explanation.contributions.length} contributions
            </summary>
            <div className="table-scroll">
              <table>
                <caption className="sr-only">
                  SHAP contributions to the base model probability
                </caption>
                <thead>
                  <tr>
                    <th>Feature</th>
                    <th>Answer</th>
                    <th>Contribution (pp)</th>
                  </tr>
                </thead>
                <tbody>
                  {[...result.explanation.contributions]
                    .sort((a, b) => Math.abs(b.value) - Math.abs(a.value))
                    .map((c) => (
                      <tr key={c.feature}>
                        <td>{c.label}</td>
                        <td>
                          {displayValue(
                            metadata.features.find(
                              (f) => f.name === c.feature,
                            )!,
                            c.raw_value,
                          )}
                        </td>
                        <td>
                          {c.value > 0 ? "+" : ""}
                          {(c.value * 100).toFixed(3)}
                        </td>
                      </tr>
                    ))}
                </tbody>
              </table>
            </div>
          </details>
        </article>
      </div>
      <article className="card comparison-card">
        <div className="card-heading">
          <div>
            <p className="eyebrow">A LITTLE CONTEXT</p>
            <h3>Compare with the training data</h3>
          </div>
          <ArrowDownLeft size={21} />
        </div>
        <p className="muted small">
          BMI and day counts are compared on a common standard-deviation scale.
          Category codes are shown separately; higher codes are not a health
          ranking.
        </p>
        <Comparison result={result} metadata={metadata} />
        <details>
          <summary>Review all answers and category frequencies</summary>
          <div className="table-scroll">
            <table>
              <caption className="sr-only">
                Submitted answers and category frequencies
              </caption>
              <thead>
                <tr>
                  <th>Survey indicator</th>
                  <th>Submitted answer</th>
                  <th>Frequency in training data</th>
                </tr>
              </thead>
              <tbody>
                {metadata.features.map((f) => {
                  const b = metadata.baselines.features[f.name];
                  const v = result.input[f.name];
                  const frequency =
                    b.frequencies[String(v)] ?? b.frequencies[`${v}.0`];
                  return (
                    <tr key={f.name}>
                      <td>{f.label}</td>
                      <td>{displayValue(f, v)}</td>
                      <td>
                        {f.options.length && frequency !== undefined
                          ? percent(frequency)
                          : "Numeric measure"}
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </details>
      </article>
      <p className="result-disclaimer">
        <Info size={17} />
        {metadata.disclaimer}
      </p>
    </section>
  );
}

function ModelCard({ metadata }: { metadata: Metadata }) {
  const m = metadata.test_metrics.model;
  const importance = metadata.global_importance.feature_names
    .map((name, i) => ({ name, value: metadata.global_importance.values[i] }))
    .sort((a, b) => b.value - a.value);
  return (
    <section id="model" className="model-section">
      <div className="section-heading">
        <div>
          <p className="eyebrow">03 / KNOW THE LIMITS</p>
          <h2>Behind the prediction</h2>
        </div>
        <span className="muted small">{metadata.model_version}</span>
      </div>
      <div className="metrics-grid">
        {[
          ["Test recall", percent(m.recall), "Positive cases found"],
          [
            "Test precision",
            percent(m.precision),
            "Correct positive classifications",
          ],
          ["ROC-AUC", m.roc_auc.toFixed(3), "Ranking performance"],
          [
            "Test records",
            m.rows.toLocaleString(),
            "Untouched evaluation partition",
          ],
        ].map(([label, value, help]) => (
          <div className="metric-card" key={label}>
            <span>{label}</span>
            <strong>{value}</strong>
            <small>{help}</small>
          </div>
        ))}
      </div>
      {!m.recall_target_met && (
        <div className="notice warning">
          <Info size={18} />
          <span>
            Test recall ({percent(m.recall)}) fell below the{" "}
            {percent(metadata.threshold.recall_target)} selection goal. The
            threshold was kept frozen.
          </span>
        </div>
      )}
      <div className="model-detail-grid">
        <article className="card">
          <h3>What these numbers mean</h3>
          <p className="muted small">
            {metadata.test_metrics.evaluation_population}. Positive-class share:{" "}
            {percent(m.positive_fraction)}. Precision and calibration do not
            automatically transfer to a different population.
          </p>
          <dl className="facts">
            <div>
              <dt>Calibration</dt>
              <dd>
                {metadata.calibration.method === "sigmoid"
                  ? "Platt / sigmoid"
                  : "Isotonic"}{" "}
                · separate partition
              </dd>
            </div>
            <div>
              <dt>Threshold objective</dt>
              <dd>
                Maximize precision with recall ≥{" "}
                {percent(metadata.threshold.recall_target)}
              </dd>
            </div>
            <div>
              <dt>Brier score / log loss</dt>
              <dd>
                {m.brier_score.toFixed(3)} / {m.log_loss.toFixed(3)}
              </dd>
            </div>
            <div>
              <dt>Recall interval (95%)</dt>
              <dd>
                {m.intervals_95.recall
                  ? m.intervals_95.recall.map(percent).join(" – ")
                  : "Unavailable"}
              </dd>
            </div>
          </dl>
          <p className="muted small">
            Intervals use profile-cluster bootstrap resampling, not the original
            complex survey design.
          </p>
          <details>
            <summary>Test confusion matrix</summary>
            <table>
              <caption>Rows: observed class · columns: predicted class</caption>
              <thead>
                <tr>
                  <th>Observed</th>
                  <th>Class 0</th>
                  <th>Class 1</th>
                </tr>
              </thead>
              <tbody>
                {m.confusion_matrix.map((row, i) => (
                  <tr key={i}>
                    <th>Class {i}</th>
                    <td>{row[0]}</td>
                    <td>{row[1]}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </details>
        </article>
        <article className="card">
          <h3>Global model contributions</h3>
          <p className="muted small">
            Mean absolute Tree SHAP across{" "}
            {metadata.global_importance.sample_size} training profiles. A global
            overview, separate from your local explanation.
          </p>
          <ol className="importance-list">
            {importance.slice(0, 6).map((v, i) => (
              <li key={v.name}>
                <span className="rank">0{i + 1}</span>
                <span>
                  {metadata.features.find((f) => f.name === v.name)?.label}
                </span>
                <strong>{(v.value * 100).toFixed(2)} pp</strong>
              </li>
            ))}
          </ol>
        </article>
      </div>
      <details className="card limitations">
        <summary>Data provenance, applicability and limitations</summary>
        <p className="muted small">
          Target status: {metadata.target.mapping_status.replaceAll("_", " ")}.
        </p>
        <ul>
          {metadata.limitations.map((l) => (
            <li key={l}>{l}</li>
          ))}
        </ul>
        <p className="small">
          Source:{" "}
          <a
            href="https://www.cdc.gov/brfss/annual_data/annual_2015.html"
            target="_blank"
            rel="noreferrer"
          >
            CDC BRFSS 2015
          </a>{" "}
          and the{" "}
          <a
            href="https://www.kaggle.com/datasets/alexteboul/diabetes-health-indicators-dataset"
            target="_blank"
            rel="noreferrer"
          >
            processed dataset publisher
          </a>
          .
        </p>
      </details>
    </section>
  );
}

export default function App() {
  const [metadata, setMetadata] = useState<Metadata | null>(null);
  const [answers, setAnswers] = useState<Answers>({});
  const [group, setGroup] = useState(0);
  const [errors, setErrors] = useState<Record<string, string>>({});
  const [networkError, setNetworkError] = useState("");
  const [pending, setPending] = useState(false);
  const [sample, setSample] = useState(false);
  const [resultSample, setResultSample] = useState(false);
  const [result, setResult] = useState<Prediction | null>(null);
  const [stale, setStale] = useState(false);
  const [reload, setReload] = useState(0);
  const [sidebarOpen, setSidebarOpen] = useState(false);
  const sidebarToggle = useRef<HTMLButtonElement>(null);
  const seq = useRef(0);
  const controller = useRef<AbortController | null>(null);
  const resultHeading = useRef<HTMLDivElement>(null);

  useEffect(() => {
    const abort = new AbortController();
    api
      .metadata(abort.signal)
      .then((data) => {
        setMetadata(data);
        setAnswers(
          Object.fromEntries(data.features.map((f) => [f.name, null])),
        );
        setNetworkError("");
      })
      .catch((error) => {
        if (!abort.signal.aborted) setNetworkError(error.message);
      });
    return () => abort.abort();
  }, [reload]);
  useEffect(() => () => controller.current?.abort(), []);

  function invalidate() {
    seq.current++;
    controller.current?.abort();
    setPending(false);
    if (result) setStale(true);
    setNetworkError("");
  }
  function update(name: string, value: number | null) {
    invalidate();
    setAnswers((prev) => ({ ...prev, [name]: value }));
    setErrors((prev) => {
      const next = { ...prev };
      delete next[name];
      return next;
    });
  }
  function reset() {
    invalidate();
    setAnswers(
      Object.fromEntries(metadata!.features.map((f) => [f.name, null])),
    );
    setErrors({});
    setResult(null);
    setResultSample(false);
    setStale(false);
    setSample(false);
    setGroup(0);
  }
  function loadSample() {
    invalidate();
    setAnswers({ ...metadata!.sample_profile });
    setSample(true);
    setErrors({});
  }
  function validate(features: Feature[]) {
    const issues: Record<string, string> = {};
    for (const f of features) {
      const v = answers[f.name];
      if (v === null || v === undefined) issues[f.name] = "Choose an answer.";
      else if (
        !Number.isFinite(v) ||
        v < f.minimum ||
        v > f.maximum ||
        (f.dtype === "integer" && !Number.isInteger(v))
      )
        issues[f.name] =
          `Enter ${f.dtype === "integer" ? "a whole number" : "a number"} from ${f.minimum} to ${f.maximum}.`;
    }
    setErrors(issues);
    return issues;
  }
  function nextGroup() {
    if (!metadata) return;
    const issues = validate(
      metadata.features.filter((f) => f.group === metadata.groups[group]),
    );
    if (!Object.keys(issues).length) setGroup((g) => g + 1);
  }
  async function submit(event: React.FormEvent) {
    event.preventDefault();
    if (!metadata || pending) return;
    const issues = validate(metadata.features);
    if (Object.keys(issues).length) {
      const first = metadata.features.find((f) => issues[f.name])!;
      setGroup(metadata.groups.indexOf(first.group));
      setTimeout(() => document.getElementById(first.name)?.focus(), 0);
      return;
    }
    const id = ++seq.current;
    controller.current?.abort();
    const abort = new AbortController();
    controller.current = abort;
    setPending(true);
    setNetworkError("");
    try {
      const prediction = await api.predict(
        answers as Record<string, number>,
        abort.signal,
      );
      if (id === seq.current) {
        setResult(prediction);
        setResultSample(sample);
        setStale(false);
        setTimeout(() => resultHeading.current?.focus(), 0);
      }
    } catch (error) {
      if (id === seq.current && !abort.signal.aborted) {
        setNetworkError(
          error instanceof Error ? error.message : "The request failed.",
        );
        if (error instanceof ApiError)
          setErrors(
            Object.fromEntries(error.fields.map((f) => [f.field, f.message])),
          );
      }
    } finally {
      if (id === seq.current) setPending(false);
    }
  }

  const completed =
    metadata?.features.filter(
      (f) => answers[f.name] !== null && answers[f.name] !== undefined,
    ).length || 0;
  const current =
    metadata?.features.filter((f) => f.group === metadata.groups[group]) || [];
  return (
    <div
      className={sidebarOpen ? "app-shell sidebar-open" : "app-shell"}
      onKeyDown={(event) => {
        if (event.key === "Escape" && sidebarOpen) {
          setSidebarOpen(false);
          sidebarToggle.current?.focus();
        }
      }}
    >
      <a className="skip-link" href="#assessment">
        Skip to assessment
      </a>
      {sidebarOpen && (
        <div
          className="sidebar-backdrop"
          aria-hidden="true"
          onClick={() => setSidebarOpen(false)}
        />
      )}
      <aside className="sidebar" id="app-sidebar">
        <a className="brand" href="#top" onClick={() => setSidebarOpen(false)}>
          <span className="brand-icon">
            <HeartPulse size={26} />
          </span>
          <span>
            Diabetes<span className="brand-sub">RESEARCH STUDIO</span>
          </span>
        </a>
        <div className="workspace-label">WORKSPACE</div>
        <nav aria-label="Main navigation">
          <a
            className="nav-item active"
            href="#assessment"
            onClick={() => setSidebarOpen(false)}
          >
            <Activity size={19} />
            Assessment
            <span className="nav-dot" />
          </a>
          <a
            className="nav-item"
            href="#results"
            onClick={() => setSidebarOpen(false)}
          >
            <BarChart3 size={19} />
            Model analysis
          </a>
          <a
            className="nav-item"
            href="#model"
            onClick={() => setSidebarOpen(false)}
          >
            <Database size={19} />
            Model & data
          </a>
        </nav>
        <div className="sidebar-note">
          <FlaskConical size={22} />
          <h3>Built for understanding.</h3>
          <p>
            Explore the patterns.
            <br />
            Understand the model.
            <br />
            Know its limitations.
          </p>
          <span>RESEARCH USE ONLY</span>
        </div>
        <div className="sidebar-footer">
          <span className="dot teal" /> BRFSS 2015
          <span>21 survey indicators</span>
        </div>
      </aside>
      <div className="main-shell">
        <header className="topbar">
          <button
            className="sidebar-toggle"
            type="button"
            ref={sidebarToggle}
            aria-label={sidebarOpen ? "Close navigation" : "Open navigation"}
            aria-controls="app-sidebar"
            aria-expanded={sidebarOpen}
            onClick={() => setSidebarOpen((open) => !open)}
          >
            <span aria-hidden="true">☰</span>
          </button>
          <span>
            <span className="muted">Workspace</span>
            <ChevronRight size={14} />
            Assessment
          </span>
          <span className="privacy-label">
            <ShieldCheck size={16} /> Responses stay in this session
          </span>
        </header>
        <main id="top">
          <section className="intro">
            <div>
              <p className="eyebrow">
                <span className="dot teal" /> EXPLAINABLE MACHINE LEARNING
              </p>
              <h1>
                Understand the patterns.
                <br />
                <em>See what drives the score.</em>
              </h1>
              <p>
                Explore how 21 health indicators shape a model trained on
                historical survey data. Every result comes with an explanation.
              </p>
            </div>
            <div className="intro-mark" aria-hidden="true">
              <Activity size={74} strokeWidth={1} />
              <span>DATA → INSIGHT</span>
            </div>
          </section>
          <div className="research-note">
            <Info size={19} />
            <p>
              <strong>A research tool, with clear limits.</strong> Scores
              describe patterns in the source dataset. They are not a diagnosis
              or a validated estimate of future diabetes risk.
            </p>
          </div>
          {!metadata ? (
            <section className="card connection-state" aria-live="polite">
              {networkError ? (
                <>
                  <h2>Model service unavailable</h2>
                  <p>{networkError}</p>
                  <button
                    className="primary"
                    onClick={() => {
                      setNetworkError("");
                      setReload((n) => n + 1);
                    }}
                  >
                    Retry connection
                  </button>
                </>
              ) : (
                <>
                  <LoaderCircle className="spin" />
                  <p>Loading model information…</p>
                </>
              )}
            </section>
          ) : (
            <>
              {metadata.fixture && (
                <div className="notice warning" role="alert">
                  Synthetic test model — only for software verification. No
                  real-data performance is represented.
                </div>
              )}
              <section id="assessment" className="assessment-section">
                <div className="section-heading">
                  <div>
                    <p className="eyebrow">01 / BUILD YOUR PROFILE</p>
                    <h2>A few details. A clearer picture.</h2>
                  </div>
                  <button className="text-button" onClick={loadSample}>
                    <Sparkles size={16} /> Load sample profile
                  </button>
                </div>
                <div className="assessment-grid">
                  <article className="card form-card">
                    <div className="form-top">
                      <div>
                        <span className="step-label">
                          STEP {group + 1} OF {metadata.groups.length}
                        </span>
                        <h3>{metadata.groups[group]}</h3>
                      </div>
                      <span className="answered-count">
                        {completed} / {metadata.features.length} answered
                      </span>
                    </div>
                    <div
                      className="progress-track"
                      role="progressbar"
                      aria-label="Answers completed"
                      aria-valuenow={completed}
                      aria-valuemin={0}
                      aria-valuemax={metadata.features.length}
                    >
                      <span
                        style={{
                          width: `${(100 * completed) / metadata.features.length}%`,
                        }}
                      />
                    </div>
                    <div className="stepper" aria-label="Question groups">
                      {metadata.groups.map((g, i) => (
                        <button
                          key={g}
                          onClick={() => setGroup(i)}
                          aria-current={group === i ? "step" : undefined}
                          className={group === i ? "selected" : ""}
                        >
                          <span>
                            {metadata.features
                              .filter((f) => f.group === g)
                              .every((f) => answers[f.name] !== null) ? (
                              <Check size={12} />
                            ) : (
                              i + 1
                            )}
                          </span>
                          {g}
                        </button>
                      ))}
                    </div>
                    {sample && (
                      <p className="sample-note">
                        <FlaskConical size={15} /> Sample profile loaded. Reset
                        to enter your own answers.
                      </p>
                    )}
                    <form onSubmit={submit} noValidate>
                      <div className="fields-grid">
                        {current.map((f) => (
                          <div className="field" key={f.name}>
                            <label htmlFor={f.name}>
                              {f.label}
                              {f.unit && <span className="unit">{f.unit}</span>}
                            </label>
                            {f.options.length ? (
                              <select
                                id={f.name}
                                value={answers[f.name] ?? ""}
                                onChange={(e) =>
                                  update(
                                    f.name,
                                    e.target.value === ""
                                      ? null
                                      : Number(e.target.value),
                                  )
                                }
                                required
                                aria-invalid={!!errors[f.name]}
                                aria-describedby={`${f.name}-help ${errors[f.name] ? `${f.name}-error` : ""}`}
                              >
                                <option value="">Select an answer</option>
                                {f.options.map((o) => (
                                  <option key={o.value} value={o.value}>
                                    {o.label}
                                  </option>
                                ))}
                              </select>
                            ) : (
                              <input
                                id={f.name}
                                type="number"
                                min={f.minimum}
                                max={f.maximum}
                                step={f.step}
                                value={answers[f.name] ?? ""}
                                inputMode={
                                  f.dtype === "integer" ? "numeric" : "decimal"
                                }
                                onChange={(e) =>
                                  update(
                                    f.name,
                                    e.target.value === ""
                                      ? null
                                      : Number(e.target.value),
                                  )
                                }
                                required
                                aria-invalid={!!errors[f.name]}
                                aria-describedby={`${f.name}-help ${errors[f.name] ? `${f.name}-error` : ""}`}
                              />
                            )}
                            <p className="field-help" id={`${f.name}-help`}>
                              {f.help_text}
                            </p>
                            {errors[f.name] && (
                              <p className="field-error" id={`${f.name}-error`}>
                                {errors[f.name]}
                              </p>
                            )}
                          </div>
                        ))}
                      </div>
                      {Object.keys(errors).length > 0 && (
                        <p role="alert" className="field-error">
                          Please check {Object.keys(errors).length} unanswered
                          or invalid field(s).
                        </p>
                      )}
                      {networkError && (
                        <div role="alert" className="notice warning">
                          {networkError}
                        </div>
                      )}
                      <div className="form-actions">
                        <button
                          type="button"
                          className="text-button reset"
                          onClick={reset}
                        >
                          <RotateCcw size={15} />
                          Reset
                        </button>
                        <div className="action-group">
                          {group > 0 && (
                            <button
                              type="button"
                              className="secondary"
                              onClick={() => setGroup((g) => g - 1)}
                            >
                              <ChevronLeft size={16} />
                              Back
                            </button>
                          )}
                          {group < metadata.groups.length - 1 &&
                          completed < metadata.features.length ? (
                            <button
                              type="button"
                              className="primary"
                              onClick={nextGroup}
                            >
                              Continue
                              <ArrowRight size={17} />
                            </button>
                          ) : (
                            <button
                              type="submit"
                              className="primary"
                              disabled={pending}
                            >
                              {pending ? (
                                <>
                                  <LoaderCircle size={17} className="spin" />
                                  Calculating…
                                </>
                              ) : (
                                <>
                                  Calculate score
                                  <ArrowRight size={17} />
                                </>
                              )}
                            </button>
                          )}
                        </div>
                      </div>
                    </form>
                  </article>
                  <aside className="guide-panel">
                    <div className="guide-icon">
                      <CircleHelp size={24} />
                    </div>
                    <h3>
                      A transparent process,
                      <br />
                      from input to insight.
                    </h3>
                    <ol>
                      <li>
                        <span>1</span>
                        <div>
                          <strong>Answer the survey</strong>
                          <p>
                            Use the original definitions. All 21 answers are
                            required.
                          </p>
                        </div>
                      </li>
                      <li>
                        <span>2</span>
                        <div>
                          <strong>Explore the score</strong>
                          <p>
                            See the calibrated score and the model’s saved
                            threshold.
                          </p>
                        </div>
                      </li>
                      <li>
                        <span>3</span>
                        <div>
                          <strong>Understand the “why”</strong>
                          <p>
                            Inspect each feature’s contribution to the
                            underlying forest.
                          </p>
                        </div>
                      </li>
                    </ol>
                    <div className="guide-footer">
                      <ShieldCheck size={19} />
                      <p>
                        No account. No saved profiles.
                        <br />
                        Reset clears your answers.
                      </p>
                    </div>
                  </aside>
                </div>
              </section>
              <div
                ref={resultHeading}
                tabIndex={-1}
                className="result-anchor"
                aria-live="polite"
              >
                {result && !stale
                  ? "Analysis ready. Results are shown below."
                  : ""}
              </div>
              {result ? (
                <Result
                  result={result}
                  metadata={metadata}
                  stale={stale}
                  sample={resultSample}
                />
              ) : (
                <section id="results" className="empty-result">
                  <div className="empty-icon">
                    <BarChart3 size={26} />
                  </div>
                  <div>
                    <h3>Your analysis will appear here.</h3>
                    <p>
                      Complete the survey or load a sample profile to explore
                      the model.
                    </p>
                  </div>
                  <ArrowRight size={22} />
                </section>
              )}
              <ModelCard metadata={metadata} />
            </>
          )}
          <footer className="page-footer">
            <span>
              Diabetes Prediction{" "}
              <span className="muted">/ Research Studio</span>
            </span>
            <span>
              Historical data. Explainable models. Informed interpretation.
            </span>
          </footer>
        </main>
      </div>
    </div>
  );
}
