import Link from "next/link";

export default function HomePage() {
  const features = [
    { icon: "🧠", title: "Causal AI Engine", desc: "Propagates interventions through 6 societal dimensions via learned causal graphs" },
    { icon: "⏳", title: "Temporal Transformer", desc: "12-layer Transformer trained on 200+ years of historical indicator data" },
    { icon: "🕸️", title: "Causal GNN", desc: "Graph neural network modeling relationships between historical events" },
    { icon: "🌍", title: "World Model (RSSM)", desc: "Dreamer-style recurrent model for imagining alternative societal futures" },
    { icon: "📊", title: "Confidence Scoring", desc: "Per-dimension, per-timestep uncertainty quantification" },
    { icon: "💬", title: "Causal Explanations", desc: "Interpretable causal chain reasoning for every generated timeline" },
  ];

  const examples = [
    { q: "What if the internet was invented in 1950?", type: "Technology", year: 1950 },
    { q: "What if WWII never happened?", type: "Conflict", year: 1939 },
    { q: "What if fusion power was ready in 1970?", type: "Scientific", year: 1970 },
    { q: "What if India had 2B people in 1990?", type: "Population", year: 1990 },
  ];

  return (
    <main className="min-h-screen bg-void text-star overflow-x-hidden">
      {/* Navbar */}
      <nav className="border-b border-quantum/30 bg-cosmos/90 backdrop-blur-sm sticky top-0 z-20">
        <div className="max-w-6xl mx-auto px-6 py-4 flex items-center justify-between">
          <div className="flex items-center gap-3">
            <span className="text-2xl">⬡</span>
            <span className="font-display font-bold text-gradient text-lg">NPUS</span>
          </div>
          <div className="flex items-center gap-4">
            <Link href="/simulation" className="text-sm text-mist hover:text-star transition-colors">Simulate</Link>
            <Link href="/simulation"
              className="px-4 py-1.5 rounded-lg text-sm font-semibold bg-gradient-to-r from-pulse to-rift text-white hover:opacity-90 transition-opacity">
              Launch App →
            </Link>
          </div>
        </div>
      </nav>

      {/* Hero */}
      <section className="relative py-24 px-6 text-center overflow-hidden">
        <div className="absolute inset-0 bg-star-field" />
        <div className="absolute inset-0 bg-nebula-glow" />
        <div className="relative max-w-4xl mx-auto">
          <div className="inline-flex items-center gap-2 px-4 py-1.5 rounded-full bg-pulse/10 border border-pulse/25 text-xs font-semibold text-blue-300 mb-8">
            <span className="w-1.5 h-1.5 rounded-full bg-success animate-pulse" />
            Counterfactual Reality Engine v1.0 · Online
          </div>
          <h1 className="font-display font-bold text-5xl sm:text-6xl leading-tight mb-6">
            <span className="text-gradient">What if history</span>
            <br />
            <span className="text-star">unfolded differently?</span>
          </h1>
          <p className="text-xl text-mist max-w-2xl mx-auto mb-10 leading-relaxed">
            AI-powered counterfactual reasoning. Ask "what if" questions about history and get fully-simulated alternative timelines with causal explanations and confidence scores.
          </p>
          <div className="flex flex-col sm:flex-row gap-4 justify-center">
            <Link href="/simulation"
              className="px-8 py-4 rounded-xl font-bold text-base bg-gradient-to-r from-pulse to-rift text-white shadow-xl shadow-pulse/30 hover:shadow-pulse/50 hover:-translate-y-0.5 transition-all">
              Launch Simulator →
            </Link>
            <a href="https://github.com/yourusername/neural-parallel-universe-simulator"
              className="px-8 py-4 rounded-xl font-bold text-base glass border border-pulse/20 text-mist hover:text-star transition-colors">
              View on GitHub
            </a>
          </div>
        </div>
      </section>

      {/* Example Questions */}
      <section className="py-16 px-6 bg-cosmos/50">
        <div className="max-w-5xl mx-auto">
          <h2 className="font-display font-bold text-2xl text-center mb-10 text-gradient">Ask questions like...</h2>
          <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
            {examples.map((ex, i) => (
              <Link key={i} href="/simulation"
                className="glass rounded-xl p-5 hover-lift border-pulse group">
                <p className="text-star font-semibold mb-3 group-hover:text-gradient transition-all">"{ex.q}"</p>
                <div className="flex gap-2">
                  <span className="text-xs px-2 py-0.5 rounded bg-pulse/10 border border-pulse/20 text-blue-300">{ex.type}</span>
                  <span className="text-xs px-2 py-0.5 rounded bg-rift/10 border border-rift/20 text-purple-300">{ex.year}</span>
                </div>
              </Link>
            ))}
          </div>
        </div>
      </section>

      {/* Features */}
      <section className="py-20 px-6">
        <div className="max-w-5xl mx-auto">
          <h2 className="font-display font-bold text-2xl text-center mb-4">Architecture</h2>
          <p className="text-mist text-center text-sm mb-12 max-w-xl mx-auto">
            Six ML models working together to generate coherent, quantified, multi-dimensional alternative histories.
          </p>
          <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-5">
            {features.map((f, i) => (
              <div key={i} className="glass rounded-xl p-5 hover-lift">
                <div className="text-3xl mb-3">{f.icon}</div>
                <h3 className="font-display font-bold mb-2">{f.title}</h3>
                <p className="text-sm text-mist leading-relaxed">{f.desc}</p>
              </div>
            ))}
          </div>
        </div>
      </section>

      {/* Dimensions */}
      <section className="py-16 px-6 bg-cosmos/50">
        <div className="max-w-5xl mx-auto text-center">
          <h2 className="font-display font-bold text-2xl mb-4">6 Societal Dimensions Simulated</h2>
          <p className="text-mist text-sm mb-10">Every intervention propagates through all dimensions via causal dependency graphs.</p>
          <div className="flex flex-wrap justify-center gap-4">
            {[
              { icon: "💰", name: "Economy" },
              { icon: "⚙️", name: "Technology" },
              { icon: "📚", name: "Education" },
              { icon: "👥", name: "Population" },
              { icon: "🏛️", name: "Politics" },
              { icon: "🌍", name: "Environment" },
            ].map((d) => (
              <div key={d.name} className="flex items-center gap-3 px-5 py-3 rounded-xl glass">
                <span className="text-2xl">{d.icon}</span>
                <span className="font-semibold text-sm">{d.name}</span>
              </div>
            ))}
          </div>
        </div>
      </section>

      {/* CTA */}
      <section className="py-20 px-6 text-center">
        <div className="max-w-xl mx-auto">
          <h2 className="font-display font-bold text-3xl mb-4">Ready to explore parallel universes?</h2>
          <p className="text-mist mb-8">Generate your first alternative timeline in seconds.</p>
          <Link href="/simulation"
            className="inline-block px-10 py-4 rounded-xl font-bold text-lg bg-gradient-to-r from-pulse to-rift text-white shadow-xl shadow-pulse/30 hover:-translate-y-1 transition-transform">
            Start Simulating →
          </Link>
        </div>
      </section>

      <footer className="border-t border-quantum/20 py-8 px-6 text-center text-xs text-dim">
        Neural Parallel Universe Simulator · MIT License · Built with FastAPI, PyTorch, Next.js
      </footer>
    </main>
  );
}
