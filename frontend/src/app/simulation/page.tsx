"use client";
import { useState } from "react";
import { api, SimulationRequest, SimulationResult, InterventionType } from "@/lib/api";

const INTERVENTION_TYPES: { value: InterventionType; label: string; icon: string }[] = [
  { value: "technology", label: "Technology", icon: "⚙️" },
  { value: "population", label: "Population", icon: "👥" },
  { value: "economic", label: "Economic", icon: "💰" },
  { value: "political", label: "Political", icon: "🏛️" },
  { value: "scientific", label: "Scientific", icon: "🔬" },
  { value: "conflict", label: "Conflict", icon: "⚔️" },
  { value: "environmental", label: "Environmental", icon: "🌍" },
  { value: "social", label: "Social", icon: "🤝" },
];

const EXAMPLES = [
  { label: "🌐 Internet in 1950", type: "technology" as InterventionType, year: 1950, magnitude: 0.9, desc: "The internet was invented in 1950, 41 years before its historical debut" },
  { label: "📵 No smartphones", type: "technology" as InterventionType, year: 2007, magnitude: -0.85, desc: "Smartphones were never invented — mobile internet devices don't exist" },
  { label: "👥 India 2B in 1990", type: "population" as InterventionType, year: 1990, magnitude: 0.75, desc: "India's population reached 2 billion by 1990, 40 years ahead of projections" },
  { label: "☮️ No World War II", type: "conflict" as InterventionType, year: 1939, magnitude: -1.0, desc: "World War II never happened — no invasion of Poland in 1939" },
  { label: "⚡ Fusion in 1970", type: "scientific" as InterventionType, year: 1970, magnitude: 0.95, desc: "Nuclear fusion power became commercially viable in 1970" },
];

export default function SimulationPage() {
  const [form, setForm] = useState<SimulationRequest>({
    name: "",
    intervention_type: "technology",
    intervention_year: 1950,
    intervention_description: "",
    magnitude: 0.85,
    start_year: 1900,
    end_year: 2050,
  });
  const [loading, setLoading] = useState(false);
  const [result, setResult] = useState<SimulationResult | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [activeTab, setActiveTab] = useState("dimensions");
  const [selectedDim, setSelectedDim] = useState("economy");

  const loadExample = (ex: typeof EXAMPLES[0]) => {
    setForm((f) => ({
      ...f,
      name: ex.label,
      intervention_type: ex.type,
      intervention_year: ex.year,
      magnitude: ex.magnitude,
      intervention_description: ex.desc,
    }));
    setResult(null);
    setError(null);
  };

  const handleSubmit = async () => {
    if (!form.intervention_description || !form.name) {
      setError("Please fill in all required fields.");
      return;
    }
    setLoading(true);
    setError(null);
    try {
      const res = await api.simulate.quick(form);
      setResult(res);
      setActiveTab("dimensions");
    } catch (e: any) {
      setError(e.message || "Simulation failed");
    } finally {
      setLoading(false);
    }
  };

  const dimMeta: Record<string, { label: string; icon: string }> = {
    economy: { label: "Economy", icon: "💰" },
    technology: { label: "Technology", icon: "⚙️" },
    education: { label: "Education", icon: "📚" },
    population: { label: "Population", icon: "👥" },
    politics: { label: "Politics", icon: "🏛️" },
    environment: { label: "Environment", icon: "🌍" },
  };

  return (
    <main className="min-h-screen bg-void text-star">
      {/* Header */}
      <div className="border-b border-quantum/30 bg-cosmos/80 backdrop-blur sticky top-0 z-10">
        <div className="max-w-7xl mx-auto px-6 py-4 flex items-center justify-between">
          <div className="flex items-center gap-3">
            <span className="text-2xl">⬡</span>
            <div>
              <h1 className="font-display font-bold text-lg text-gradient">Neural Parallel Universe Simulator</h1>
              <p className="text-xs text-mist">Counterfactual Reality Engine v1.0</p>
            </div>
          </div>
          <div className="flex items-center gap-2">
            <span className="w-2 h-2 rounded-full bg-success animate-pulse" />
            <span className="text-xs text-mist">CRE Online</span>
          </div>
        </div>
      </div>

      <div className="max-w-7xl mx-auto px-6 py-8 grid grid-cols-1 lg:grid-cols-5 gap-8">
        {/* LEFT — Builder */}
        <div className="lg:col-span-2 space-y-5">
          <div>
            <h2 className="font-display text-2xl font-bold mb-1">What if...?</h2>
            <p className="text-sm text-mist">Define a hypothetical change to history and simulate its cascade effects.</p>
          </div>

          {/* Examples */}
          <div>
            <p className="text-xs text-dim font-semibold uppercase tracking-wide mb-2">Quick Examples</p>
            <div className="flex flex-wrap gap-2">
              {EXAMPLES.map((ex) => (
                <button key={ex.label} onClick={() => loadExample(ex)}
                  className="text-xs px-3 py-1.5 rounded-full border border-pulse/20 bg-pulse/5 text-nova hover:bg-pulse/15 transition-all">
                  {ex.label}
                </button>
              ))}
            </div>
          </div>

          {/* Form */}
          <div className="glass rounded-xl p-5 space-y-4">
            <div>
              <label className="text-xs text-mist font-semibold uppercase tracking-wide mb-1.5 block">Scenario Name</label>
              <input value={form.name} onChange={(e) => setForm({ ...form, name: e.target.value })}
                className="w-full bg-white/5 border border-pulse/20 rounded-lg px-3 py-2 text-sm text-star placeholder-dim outline-none focus:border-pulse/50 transition-colors"
                placeholder="Internet in 1950" />
            </div>

            <div>
              <label className="text-xs text-mist font-semibold uppercase tracking-wide mb-1.5 block">Intervention Description *</label>
              <textarea value={form.intervention_description}
                onChange={(e) => setForm({ ...form, intervention_description: e.target.value })}
                className="w-full bg-white/5 border border-pulse/20 rounded-lg px-3 py-2 text-sm text-star placeholder-dim outline-none focus:border-pulse/50 transition-colors resize-none"
                rows={3} placeholder="The internet was invented in 1950..." />
            </div>

            <div className="grid grid-cols-2 gap-3">
              <div>
                <label className="text-xs text-mist font-semibold uppercase tracking-wide mb-1.5 block">Type</label>
                <select value={form.intervention_type}
                  onChange={(e) => setForm({ ...form, intervention_type: e.target.value as InterventionType })}
                  className="w-full bg-nebula border border-pulse/20 rounded-lg px-3 py-2 text-sm text-star outline-none focus:border-pulse/50">
                  {INTERVENTION_TYPES.map((t) => (
                    <option key={t.value} value={t.value}>{t.icon} {t.label}</option>
                  ))}
                </select>
              </div>
              <div>
                <label className="text-xs text-mist font-semibold uppercase tracking-wide mb-1.5 block">Year</label>
                <input type="number" value={form.intervention_year}
                  onChange={(e) => setForm({ ...form, intervention_year: parseInt(e.target.value) })}
                  min={1800} max={2024}
                  className="w-full bg-white/5 border border-pulse/20 rounded-lg px-3 py-2 text-sm text-star outline-none focus:border-pulse/50" />
              </div>
            </div>

            <div>
              <div className="flex items-center justify-between mb-1.5">
                <label className="text-xs text-mist font-semibold uppercase tracking-wide">Magnitude</label>
                <span className={`text-sm font-bold font-mono ${form.magnitude >= 0 ? "text-success" : "text-danger"}`}>
                  {form.magnitude >= 0 ? "+" : ""}{form.magnitude.toFixed(2)}
                </span>
              </div>
              <input type="range" min={-100} max={100}
                value={Math.round(form.magnitude * 100)}
                onChange={(e) => setForm({ ...form, magnitude: parseInt(e.target.value) / 100 })}
                className="w-full accent-pulse h-1.5 rounded cursor-pointer" />
              <div className="flex justify-between text-xs text-dim mt-1">
                <span>−1.0 (suppress)</span>
                <span>0</span>
                <span>+1.0 (amplify)</span>
              </div>
            </div>

            <div className="grid grid-cols-2 gap-3">
              <div>
                <label className="text-xs text-mist font-semibold uppercase tracking-wide mb-1.5 block">From Year</label>
                <input type="number" value={form.start_year}
                  onChange={(e) => setForm({ ...form, start_year: parseInt(e.target.value) })}
                  className="w-full bg-white/5 border border-pulse/20 rounded-lg px-3 py-2 text-sm text-star outline-none focus:border-pulse/50" />
              </div>
              <div>
                <label className="text-xs text-mist font-semibold uppercase tracking-wide mb-1.5 block">To Year</label>
                <input type="number" value={form.end_year}
                  onChange={(e) => setForm({ ...form, end_year: parseInt(e.target.value) })}
                  className="w-full bg-white/5 border border-pulse/20 rounded-lg px-3 py-2 text-sm text-star outline-none focus:border-pulse/50" />
              </div>
            </div>

            {error && (
              <div className="bg-danger/10 border border-danger/30 rounded-lg px-3 py-2 text-xs text-red-300">{error}</div>
            )}

            <button onClick={handleSubmit} disabled={loading}
              className="w-full py-3 rounded-lg font-semibold text-sm bg-gradient-to-r from-pulse to-rift text-white
                         hover:opacity-90 disabled:opacity-50 disabled:cursor-not-allowed transition-all shadow-lg shadow-pulse/20 flex items-center justify-center gap-2">
              {loading ? (
                <><span className="w-4 h-4 border-2 border-white/30 border-t-white rounded-full animate-spin" />Running CRE...</>
              ) : (
                <><span>▶</span> Simulate Alternative Timeline</>
              )}
            </button>
          </div>
        </div>

        {/* RIGHT — Results */}
        <div className="lg:col-span-3">
          {!result && !loading && (
            <div className="h-full flex flex-col items-center justify-center text-center py-24">
              <div className="text-6xl mb-6 opacity-30">⬡</div>
              <p className="text-mist text-lg font-medium mb-2">No simulation running</p>
              <p className="text-dim text-sm">Configure a scenario and click Run to generate an alternative timeline</p>
            </div>
          )}

          {loading && (
            <div className="flex flex-col items-center justify-center py-24 gap-4">
              <div className="w-12 h-12 border-2 border-pulse/20 border-t-pulse rounded-full animate-spin" />
              <p className="text-mist text-sm">Counterfactual Reality Engine processing...</p>
              <div className="text-xs text-dim space-y-1 text-center">
                <p>🔍 Parsing causal intervention...</p>
                <p>🕸️ Building causal dependency graph...</p>
                <p>⏱ Propagating through 6 dimensions...</p>
                <p>📊 Generating timeline events...</p>
              </div>
            </div>
          )}

          {result && (
            <div className="space-y-5">
              {/* Header */}
              <div className="glass-strong rounded-xl p-5">
                <div className="flex items-start justify-between mb-3">
                  <div>
                    <h3 className="font-display font-bold text-lg mb-1">{result.intervention.description}</h3>
                    <p className="text-sm text-mist">{result.summary}</p>
                  </div>
                  <button onClick={() => setResult(null)} className="text-dim hover:text-mist text-lg ml-4">✕</button>
                </div>
                <div className="flex flex-wrap gap-2">
                  <span className={`text-xs px-2.5 py-1 rounded-md font-semibold border ${result.overall_confidence > 0.7 ? "bg-success/10 border-success/30 text-emerald-400" : result.overall_confidence > 0.4 ? "bg-warn/10 border-warn/30 text-yellow-400" : "bg-danger/10 border-danger/30 text-red-400"}`}>
                    Confidence {(result.overall_confidence * 100).toFixed(0)}%
                  </span>
                  <span className="text-xs px-2.5 py-1 rounded-md bg-pulse/10 border border-pulse/20 text-blue-300 font-semibold">
                    Divergence {(result.divergence_score * 100).toFixed(1)}%
                  </span>
                  <span className="text-xs px-2.5 py-1 rounded-md bg-rift/10 border border-rift/20 text-purple-300 font-semibold">
                    {result.intervention.type.charAt(0).toUpperCase() + result.intervention.type.slice(1)} · {result.intervention.year}
                  </span>
                  <span className="text-xs px-2.5 py-1 rounded-md bg-white/5 border border-white/10 text-mist font-semibold">
                    {result.events.length} events
                  </span>
                </div>
              </div>

              {/* Tabs */}
              <div className="border-b border-quantum/30">
                <div className="flex gap-1">
                  {["dimensions","timeline","causal","changes"].map((tab) => (
                    <button key={tab} onClick={() => setActiveTab(tab)}
                      className={`px-4 py-2.5 text-xs font-semibold capitalize transition-colors border-b-2 -mb-px ${activeTab === tab ? "border-pulse text-blue-300" : "border-transparent text-dim hover:text-mist"}`}>
                      {tab === "changes" ? "Key Changes" : tab.charAt(0).toUpperCase() + tab.slice(1)}
                    </button>
                  ))}
                </div>
              </div>

              {/* Dimensions Tab */}
              {activeTab === "dimensions" && (
                <div>
                  <div className="grid grid-cols-2 sm:grid-cols-3 gap-3 mb-5">
                    {Object.entries(dimMeta).map(([dim, meta]) => {
                      const states = result.dimension_trajectories[dim];
                      if (!states) return null;
                      const last = states[states.length - 1];
                      const isPos = last.delta_percent > 0;
                      const isNeg = last.delta_percent < 0;
                      return (
                        <button key={dim} onClick={() => setSelectedDim(dim)}
                          className={`glass rounded-xl p-4 text-left transition-all hover-lift ${selectedDim === dim ? "border-pulse/50 bg-pulse/5" : ""}`}>
                          <div className="flex items-center gap-2 mb-2">
                            <span className="text-lg">{meta.icon}</span>
                            <span className="text-xs font-semibold text-mist uppercase tracking-wide">{meta.label}</span>
                          </div>
                          <div className={`text-2xl font-bold font-display ${isPos ? "text-success" : isNeg ? "text-danger" : "text-mist"}`}>
                            {isPos ? "+" : ""}{last.delta_percent.toFixed(1)}%
                          </div>
                          <div className="mt-2 h-1 bg-white/5 rounded-full overflow-hidden">
                            <div className={`h-full rounded-full transition-all duration-1000 ${isPos ? "bg-success" : "bg-danger"}`}
                              style={{ width: `${Math.min(100, Math.abs(last.delta_percent) * 2)}%` }} />
                          </div>
                          <div className="text-xs text-dim mt-1">Conf: {(last.confidence * 100).toFixed(0)}%</div>
                        </button>
                      );
                    })}
                  </div>
                  {/* Selected dim detail */}
                  {result.dimension_trajectories[selectedDim] && (
                    <div className="glass rounded-xl p-4">
                      <h4 className="text-sm font-semibold mb-3 flex items-center gap-2">
                        <span>{dimMeta[selectedDim]?.icon}</span>
                        {dimMeta[selectedDim]?.label} Trajectory
                      </h4>
                      <div className="space-y-1 max-h-48 overflow-y-auto">
                        {result.dimension_trajectories[selectedDim]
                          .filter((_, i) => i % 5 === 0)
                          .map((s) => (
                            <div key={s.year} className="flex items-center gap-3 text-xs">
                              <span className="text-dim w-12 font-mono">{s.year}</span>
                              <div className="flex-1 flex items-center gap-2">
                                <div className="w-20 h-1.5 bg-dim/30 rounded-full overflow-hidden">
                                  <div className="h-full bg-mist/40 rounded-full" style={{ width: `${s.baseline}%` }} />
                                </div>
                                <div className="w-20 h-1.5 bg-dim/30 rounded-full overflow-hidden">
                                  <div className={`h-full rounded-full ${s.delta_percent > 0 ? "bg-success" : "bg-danger"}`}
                                    style={{ width: `${s.counterfactual}%` }} />
                                </div>
                              </div>
                              <span className={`w-14 text-right font-mono ${s.delta_percent > 0 ? "text-success" : s.delta_percent < 0 ? "text-danger" : "text-dim"}`}>
                                {s.delta_percent > 0 ? "+" : ""}{s.delta_percent.toFixed(1)}%
                              </span>
                            </div>
                          ))}
                      </div>
                      <div className="flex items-center gap-4 mt-3 text-xs text-dim">
                        <span className="flex items-center gap-1.5"><span className="w-3 h-1 bg-mist/40 rounded" />Baseline</span>
                        <span className="flex items-center gap-1.5"><span className="w-3 h-1 bg-success rounded" />Alternative</span>
                      </div>
                    </div>
                  )}
                </div>
              )}

              {/* Timeline Tab */}
              {activeTab === "timeline" && (
                <div className="space-y-0">
                  {result.events.map((event, i) => (
                    <div key={i} className="flex gap-4 pb-4">
                      <div className="flex flex-col items-center">
                        <div className={`w-9 h-9 rounded-full flex items-center justify-center text-xs font-bold flex-shrink-0 ${event.is_divergence_point ? "bg-rift/20 border border-rift/50 text-purple-300" : "bg-pulse/10 border border-pulse/20 text-blue-300"}`}>
                          {event.is_divergence_point ? "✦" : event.year.toString().slice(2)}
                        </div>
                        {i < result.events.length - 1 && <div className="w-px flex-1 bg-gradient-to-b from-pulse/20 to-transparent mt-1" />}
                      </div>
                      <div className="glass rounded-lg p-3 flex-1 mb-1">
                        <div className="flex items-start justify-between mb-1">
                          <span className="text-xs font-bold text-blue-300">{event.year}</span>
                          <span className="text-xs text-dim">P={event.probability.toFixed(2)}</span>
                        </div>
                        <p className="text-sm font-semibold text-star mb-1">{event.title}</p>
                        <p className="text-xs text-mist">{event.description}</p>
                        <div className="flex gap-1 mt-2">
                          {Array.from({ length: 5 }, (_, j) => (
                            <span key={j} className={`w-2 h-2 rounded-full ${j < Math.round(event.impact_score * 5) ? "bg-warn" : "bg-dim/30"}`} />
                          ))}
                          <span className="text-xs text-dim ml-1">impact</span>
                        </div>
                      </div>
                    </div>
                  ))}
                </div>
              )}

              {/* Causal Tab */}
              {activeTab === "causal" && (
                <div className="glass rounded-xl p-5">
                  <div className="prose prose-invert prose-sm max-w-none">
                    {result.causal_explanation.split("\n").map((line, i) => (
                      <p key={i} className={`text-sm mb-2 ${line.startsWith("**") ? "font-bold text-star" : "text-mist"}`}>
                        {line.replace(/\*\*/g, "")}
                      </p>
                    ))}
                  </div>
                </div>
              )}

              {/* Key Changes Tab */}
              {activeTab === "changes" && (
                <div className="space-y-2">
                  {result.key_differences.map((diff, i) => (
                    <div key={i} className="glass rounded-lg p-3 flex items-start gap-3">
                      <span className="text-rift text-sm mt-0.5 flex-shrink-0">◆</span>
                      <p className="text-sm text-mist">{diff}</p>
                    </div>
                  ))}
                </div>
              )}
            </div>
          )}
        </div>
      </div>
    </main>
  );
}
