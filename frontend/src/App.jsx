import { useEffect, useMemo, useState } from "react";
import "./App.css";

const API = "http://127.0.0.1:5000";

const initialForm = {
  Age: 30, Income: 50000, LoanAmount: 30000, CreditScore: 650,
  MonthsEmployed: 36, NumCreditLines: 3, InterestRate: 10,
  LoanTerm: 36, DTIRatio: 0.35,
  Education: "Bachelor's", EmploymentType: "Full-time", MaritalStatus: "Single",
  HasMortgage: "No", HasDependents: "No", LoanPurpose: "Home", HasCoSigner: "Yes"
};

const numericFields = [
  ["Age", "Age", "number", 1], ["Income", "Annual Income", "number", 1],
  ["LoanAmount", "Loan Amount", "number", 1], ["CreditScore", "Credit Score", "number", 1],
  ["MonthsEmployed", "Months Employed", "number", 1], ["NumCreditLines", "Number of Credit Lines", "number", 1],
  ["InterestRate", "Interest Rate (%)", "number", 0.01], ["LoanTerm", "Loan Term (Months)", "number", 1],
  ["DTIRatio", "Debt-to-Income Ratio", "number", 0.01]
];

const categoricalFields = [
  ["Education", "Education", ["High School", "Bachelor's", "Master's", "PhD"]],
  ["EmploymentType", "Employment Type", ["Full-time", "Part-time", "Self-employed", "Unemployed"]],
  ["MaritalStatus", "Marital Status", ["Single", "Married", "Divorced"]],
  ["HasMortgage", "Has Mortgage", ["Yes", "No"]],
  ["HasDependents", "Has Dependents", ["Yes", "No"]],
  ["LoanPurpose", "Loan Purpose", ["Auto", "Business", "Education", "Home", "Other"]],
  ["HasCoSigner", "Has Co-Signer", ["Yes", "No"]]
];

function App() {
  const [form, setForm] = useState(initialForm);
  const [result, setResult] = useState(null);
  const [dashboard, setDashboard] = useState(null);
  const [loading, setLoading] = useState(false);
  const [message, setMessage] = useState("");
  const [whatIfField, setWhatIfField] = useState("CreditScore");
  const [whatIfValue, setWhatIfValue] = useState(750);
  const [whatIfResult, setWhatIfResult] = useState(null);
  const [review, setReview] = useState("Pending");

  useEffect(() => {
    fetch(`${API}/dashboard`).then(r => r.json()).then(setDashboard).catch(() => {});
  }, []);

  const update = (key, value) => setForm(prev => ({ ...prev, [key]: value }));

  const submit = async (e) => {
    e.preventDefault(); setLoading(true); setMessage(""); setResult(null);
    try {
      const response = await fetch(`${API}/predict`, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(form) });
      const data = await response.json();
      if (!response.ok) throw new Error(data.error || "Prediction failed");
      setResult(data); setReview("Pending");
    } catch (err) { setMessage(err.message); }
    finally { setLoading(false); }
  };

  const runWhatIf = async () => {
    if (!result) return setMessage("Predict the applicant first.");
    const changed = { ...form, [whatIfField]: numericFields.some(x => x[0] === whatIfField) ? Number(whatIfValue) : whatIfValue };
    try {
      const response = await fetch(`${API}/what-if`, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ original: form, changed }) });
      const data = await response.json();
      if (!response.ok) throw new Error(data.error || "What-if failed");
      setWhatIfResult(data); setMessage("");
    } catch (err) { setMessage(err.message); }
  };

  const gaugeStyle = useMemo(() => ({ background: `conic-gradient(#18a558 ${result?.risk_score || 0}%, #e5e7eb 0)` }), [result]);

  return <div className="page">
    <header className="hero"><div className="hero-icon">◉</div><div><h1>LOAN DEFAULT PREDICTION</h1><p>AI-powered credit risk assessment and explainability</p></div></header>

    <main>
      <section className="card input-card">
        <div className="section-title"><span>01</span><div><h2>Loan Applicant</h2><p>Input / Web Form → Data Validation</p></div></div>
        <form onSubmit={submit}>
          <div className="form-grid">
            {numericFields.map(([key, label, type, step]) => <label key={key}>{label}<input type={type} step={step} value={form[key]} onChange={e => update(key, e.target.value === "" ? "" : Number(e.target.value))} required /></label>)}
            {categoricalFields.map(([key, label, options]) => <label key={key}>{label}<select value={form[key]} onChange={e => update(key, e.target.value)}>{options.map(o => <option key={o}>{o}</option>)}</select></label>)}
          </div>
          <button className="primary" disabled={loading}>{loading ? "Analyzing..." : "Predict Loan Risk"}</button>
        </form>
        {message && <div className="error">{message}</div>}
      </section>

      {result && <>
        <section className="results-row">
          <div className="card metric"><span>Default Probability</span><strong>{result.default_probability_percentage}%</strong><small>Model probability of default</small></div>
          <div className="card metric"><span>Risk Score</span><strong>{result.risk_score}<small className="inline"> / 100</small></strong><div className="gauge"><div className="gauge-inner">{Math.round(result.risk_score)}</div></div></div>
          <div className={`card metric risk-${result.risk_category.replace(" ", "-").toLowerCase()}`}><span>Risk Category</span><strong>{result.risk_category}</strong><small>Decision support classification</small></div>
        </section>

        <section className="three-col">
          <div className="card"><div className="mini-title">Risk Category</div><div className="risk-list"><span>🟢 Low Risk <b>0–30</b></span><span>🟡 Moderate Risk <b>31–60</b></span><span>🟠 High Risk <b>61–80</b></span><span>🔴 Critical Risk <b>81–100</b></span></div></div>
          <div className="card"><div className="mini-title">Explainability — Why?</div>{result.explanation.map((x, i) => <div className="factor" key={x.feature}><div><b>{i + 1}. {x.feature}</b><span>{String(x.value)}</span></div><div className="bar"><i style={{ width: `${Math.min(100, Math.max(8, x.importance * 1200))}%` }} /></div><small className={x.impact.startsWith("Increases") ? "up" : "down"}>{x.impact}</small></div>)}</div>
          <div className="card"><div className="mini-title">What-if Engine</div><p className="muted">Change one numeric input and see how the risk changes.</p><select value={whatIfField} onChange={e => setWhatIfField(e.target.value)}>{numericFields.map(x => <option key={x[0]} value={x[0]}>{x[1]}</option>)}</select><input className="whatif-input" type="number" step="0.01" value={whatIfValue} onChange={e => setWhatIfValue(e.target.value)} /><button className="secondary" onClick={runWhatIf}>Run What-if</button>{whatIfResult && <div className="whatif-result"><b>{whatIfResult.original_score} → {whatIfResult.new_score}</b><span>{whatIfResult.original_category} → {whatIfResult.new_category}</span><em>{whatIfResult.score_change > 0 ? "+" : ""}{whatIfResult.score_change} score change</em></div>}</div>
        </section>
      </>}

      {dashboard && <section className="card dashboard"><div className="section-title"><span>02</span><div><h2>Credit Risk Dashboard</h2><p>Dataset-level risk distribution and model drivers</p></div></div><div className="dash-grid"><div><b>Total Applications</b><strong>{dashboard.total_applications.toLocaleString()}</strong><div className="dash-line low">Low Risk <span>{dashboard.low_risk.toLocaleString()}</span></div><div className="dash-line moderate">Moderate Risk <span>{dashboard.moderate_risk.toLocaleString()}</span></div><div className="dash-line high">High Risk <span>{dashboard.high_risk.toLocaleString()}</span></div><div className="dash-line critical">Critical Risk <span>{dashboard.critical_risk.toLocaleString()}</span></div></div><div className="distribution"><b>Risk Distribution</b><div className="donut" style={{background:`conic-gradient(#18a558 0 ${dashboard.low_risk/dashboard.total_applications*100}%, #f0c419 0 ${(dashboard.low_risk+dashboard.moderate_risk)/dashboard.total_applications*100}%, #f08a24 0 ${(dashboard.low_risk+dashboard.moderate_risk+dashboard.high_risk)/dashboard.total_applications*100}%, #d93025 0 100%)`}}><div>{Math.round(dashboard.low_risk/dashboard.total_applications*100)}%</div></div></div><div className="average"><b>Average Risk Score</b><strong>{dashboard.average_risk_score}</strong><span>/100</span></div><div><b>Top Risk Factors</b>{dashboard.top_risk_factors.map((x,i)=><div className="top-factor" key={x.feature}><span>{i+1}. {x.feature}</span><div><i style={{width:`${x.importance*100}%`}} /></div></div>)}</div></div></section>}

      {result && <section className="card human"><div className="human-icon">◉</div><div><h2>Human Review</h2><p>Final decision by credit analyst / loan officer</p></div><select value={review} onChange={e => setReview(e.target.value)}><option>Pending</option><option>Approved</option><option>Rejected</option><option>Needs Review</option></select><span className={`review-status ${review.toLowerCase().replace(" ", "-")}`}>{review}</span></section>}
    </main>
  </div>;
}
export default App;
