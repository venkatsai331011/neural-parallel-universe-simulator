# System Architecture

## High-Level Architecture

```
┌─────────────────────────────────────────────────────────────────────────┐
│                         Frontend — Next.js 14                           │
│                                                                         │
│   Home  │  Simulation  │  Timeline Explorer  │  Research Dashboard     │
│                                                                         │
│   React Components + TailwindCSS + Recharts + D3.js                    │
└──────────────────────────────┬──────────────────────────────────────────┘
                               │  REST API (JSON)
                               ▼
┌─────────────────────────────────────────────────────────────────────────┐
│                         Backend — FastAPI                               │
│                                                                         │
│  POST /simulate/quick    GET /timeline/presets   GET /history/events   │
│  POST /simulate/         POST /explain/           GET /metrics/         │
│                                                                         │
│  Middleware: CORS, GZip, Request Timing, Global Error Handler          │
└────────┬──────────────┬──────────────────┬──────────────────────────────┘
         │              │                  │
         ▼              ▼                  ▼
┌───────────────┐  ┌──────────┐  ┌─────────────────────────────────────┐
│  PostgreSQL   │  │  Redis   │  │   ML Inference Layer                │
│  (Neon)       │  │  Cache   │  │                                     │
│               │  │          │  │  ┌────────────────────────────────┐ │
│  Scenarios    │  │  Results │  │  │  Counterfactual Reality Engine  │ │
│  Simulations  │  │  Cache   │  │  │                                │ │
│  Historical   │  │  Session │  │  │  • Causal Dependency Graph     │ │
│  Events       │  │          │  │  │  • Temporal Propagation        │ │
│  Economic     │  └──────────┘  │  │  • Second-Order Interactions   │ │
│  Indicators   │                │  │  • Confidence Estimation       │ │
└───────────────┘                │  └────────────────────────────────┘ │
                                 │                                      │
                                 │  ┌────────────────────────────────┐ │
                                 │  │  ML Model Registry              │ │
                                 │  │                                 │ │
                                 │  │  Temporal Transformer (12L)     │ │
                                 │  │  Causal GNN (GraphSAGE+Attn)   │ │
                                 │  │  World Model (RSSM/Dreamer)    │ │
                                 │  │  RL Simulator (PPO)            │ │
                                 │  └────────────────────────────────┘ │
                                 └─────────────────────────────────────┘
                                                │
                               ┌────────────────▼──────────────────────┐
                               │         Celery Workers                 │
                               │                                        │
                               │  Queue: simulations  data  training   │
                               │                                        │
                               │  run_simulation_task                   │
                               │  collect_data_task                     │
                               │  train_model_task                      │
                               └────────────────────────────────────────┘
```

## Data Architecture

```
Data Sources                   Processing Pipeline            Storage
────────────                   ───────────────────            ───────
World Bank API  ──►  WorldBankCollector  ──►  MissingValueImputer  ──►  PostgreSQL
UN Datasets     ──►  EventCollector      ──►  IndicatorNormalizer  ──►  S3 (large)
IMF API         ──►  IMFCollector        ──►  DimensionAggregator  ──►  Parquet files
Historical DB   ──►  EventScraper        ──►  LagFeatureGenerator  ──►  Feature Store
Knowledge Graph ──►  GraphBuilder        ──►  SequenceBuilder      ──►  PyTorch tensors
```

## Model Architecture

### Temporal Transformer
- Input: (B, T=100, D=6) historical indicator sequences
- Architecture: 12-layer Transformer encoder, d_model=256, 8 heads
- Position encoding: Sinusoidal + year embedding + intervention type embedding
- Output: (B, H=50, D=6) 50-year forecast per dimension
- Parameters: ~18M

### Causal GNN
- Nodes: Historical events / entities (N~500 in knowledge graph)
- Edges: Causal relationships with typed weights
- Architecture: 4-layer GraphSAGE with causal edge attention (4 heads)
- Output: Counterfactual node states + causal influence scores
- Parameters: ~2M

### World Model (RSSM)
- Deterministic path: 2-layer GRU, hidden=256
- Stochastic path: 32 × 32-class categorical variables (Gumbel-Softmax)
- Encoder: 2-layer MLP obs_dim→128
- Decoder: 3-layer MLP → obs reconstruction
- Used for: imagination rollouts, long-horizon prediction
- Parameters: ~5M

### Counterfactual Reality Engine (novel)
- Causal weight matrix: 8 intervention types × 6 dimensions
- Temporal propagation: S-curve decay φ(t) = (1-e^{-Δt/8})·e^{-Δt/80}
- Second-order interactions: 6×6 cross-dimension matrix
- Confidence model: Temporal decay + magnitude calibration
- Real-time, no GPU required

### RL Simulator (PPO)
- State: World model latent (det + stochastic)
- Action: 8-dimensional intervention vector (continuous)
- Reward: Weighted societal wellbeing progress across 6 dimensions
- Uses world model for all rollouts (imagination-based RL)

## Deployment Architecture

```
                          ┌────────────────────────────────┐
                          │    Vercel Edge Network         │
                          │    Frontend (Next.js 14)       │
                          │    CDN + ISR caching           │
                          └──────────────┬─────────────────┘
                                         │ API calls
                          ┌──────────────▼─────────────────┐
                          │    Render.com                  │
                          │    FastAPI (4 workers)         │
                          │    + Celery workers            │
                          └──────────────┬─────────────────┘
                                         │
               ┌─────────────────────────┼──────────────────────┐
               │                         │                      │
  ┌────────────▼──────┐   ┌──────────────▼──────┐  ┌───────────▼────────┐
  │  Neon PostgreSQL  │   │  Upstash Redis       │  │  AWS S3            │
  │  (persistent DB)  │   │  (cache + broker)    │  │  (model weights)   │
  └───────────────────┘   └─────────────────────┘   └────────────────────┘
```
