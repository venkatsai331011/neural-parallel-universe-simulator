# 🌌 Neural Parallel Universe Simulator

> An AI system that generates alternative historical timelines and answers counterfactual "what if" questions using causal inference, graph learning, and world models.

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.104-green.svg)](https://fastapi.tiangolo.com)
[![Next.js](https://img.shields.io/badge/Next.js-14-black.svg)](https://nextjs.org)

## What It Does

Ask questions like:
- *"What if the internet had been invented in 1950?"*
- *"What if India had 2 billion people in 1990?"*
- *"What if smartphones never existed?"*
- *"What if World War II never happened?"*

The system propagates effects through economy, population, technology, education, and politics to generate a full alternative timeline with confidence scores and causal explanations.

## Architecture

```
┌─────────────────────────────────────────────────────────┐
│                   Frontend (Next.js 14)                  │
│  Timeline Explorer │ Scenario Builder │ Reality Comparator│
└──────────────────────────┬──────────────────────────────┘
                           │ REST + WebSocket
┌──────────────────────────▼──────────────────────────────┐
│                  Backend (FastAPI)                        │
│  /simulate  /timeline  /scenario  /explain  /metrics     │
└──────┬───────────┬───────────┬───────────┬──────────────┘
       │           │           │           │
┌──────▼──┐  ┌─────▼───┐ ┌────▼────┐ ┌───▼──────┐
│Temporal │  │  Graph  │ │  World  │ │Causal RL │
│Transform│  │   NN    │ │  Model  │ │ Engine   │
└─────────┘  └─────────┘ └─────────┘ └──────────┘
       │           │           │           │
┌──────▼───────────▼───────────▼───────────▼──────────────┐
│           Counterfactual Reality Engine (CRE)            │
│  Intervention → Propagation → Timeline → Confidence      │
└──────────────────────────┬──────────────────────────────┘
                           │
┌──────────────────────────▼──────────────────────────────┐
│        Data Layer (PostgreSQL + Redis + S3)              │
│  Historical Events │ Economic Indicators │ Knowledge Graph│
└─────────────────────────────────────────────────────────┘
```

## Quick Start

### Prerequisites
- Python 3.11+
- Node.js 20+
- Docker & Docker Compose
- PostgreSQL 15+
- Redis 7+

### 1. Clone & Setup

```bash
git clone https://github.com/yourusername/neural-parallel-universe-simulator
cd neural-parallel-universe-simulator
cp .env.example .env
```

### 2. Run with Docker

```bash
docker compose up --build
```

### 3. Manual Setup

```bash
# Backend
cd backend
pip install -r requirements.txt
uvicorn main:app --reload --port 8000

# Frontend
cd frontend
npm install
npm run dev
```

Access:
- Frontend: http://localhost:3000
- API Docs: http://localhost:8000/docs
- Grafana: http://localhost:3001

## Key Features

- **Counterfactual Reality Engine**: Propagates hypothetical changes through 6 societal dimensions
- **Temporal Transformer**: Learns historical evolution patterns from 200+ years of data
- **Causal Graph Network**: Models relationships between historical events
- **World Model**: Predicts state transitions under alternative conditions
- **Interactive Timeline**: Visualizes divergence points and alternative futures
- **Confidence Scoring**: Quantifies uncertainty at every step

## ML Models

| Model | Purpose | Architecture |
|-------|---------|-------------|
| Temporal Transformer | Historical pattern learning | 12-layer Transformer |
| Causal GNN | Event relationship modeling | GraphSAGE + Attention |
| World Model | State transition prediction | RSSM (Dreamer-style) |
| Counterfactual Generator | Alternative timeline synthesis | VAE + Diffusion |
| Causal Inference Engine | Effect estimation | DoWhy + Neural nets |
| RL Simulator | Long-term outcome simulation | PPO + World Model |

## Deployment

See [Deployment Guide](docs/Deployment.md) for full instructions.

```bash
# Production
docker compose -f docker-compose.prod.yml up -d
```

## Contributing

See [Contributing Guide](docs/Contributing.md).

## License

MIT License — see [LICENSE](LICENSE)

## Citation

```bibtex
@software{neural_parallel_universe_2024,
  title={Neural Parallel Universe Simulator},
  year={2024},
  note={AI system for counterfactual historical reasoning}
}
```
