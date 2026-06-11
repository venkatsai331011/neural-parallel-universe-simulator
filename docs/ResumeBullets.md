# Resume Bullets — Neural Parallel Universe Simulator

---

## 5 Resume Bullet Points

• Built an AI system that generates alternative versions of history by propagating a single "what if" change through economy, technology, population, education, and politics — producing a full timeline with confidence scores.

• Designed a novel Counterfactual Reality Engine using causal dependency graphs and temporal S-curve propagation to simulate how major events like "no World War II" or "internet in 1950" would have reshaped the next 100 years.

• Combined a 12-layer Temporal Transformer, a Causal Graph Neural Network, a Dreamer-style World Model, and a PPO reinforcement learning simulator to generate coherent multi-dimensional societal forecasts.

• Built an interactive web platform where users type any "what if" question, see six societal dimensions diverge from real history on a live chart, and read the exact causal chain that explains every change.

• Deployed the full system with FastAPI, PostgreSQL, Redis, Celery workers, Docker Compose, and a CI/CD pipeline — with Next.js frontend on Vercel and automated model evaluation against a human-rated benchmark of 50 historical counterfactuals.

---

## Git Commands — Push to GitHub

```bash
# 1. Initialize repo
cd neural-parallel-universe-simulator
git init

# 2. Stage all files
git add .

# 3. Initial commit
git commit -m "feat: Neural Parallel Universe Simulator v1.0

- Counterfactual Reality Engine (CRE) — novel causal propagation model
- Temporal Transformer (12-layer) for historical pattern learning
- Causal GNN (GraphSAGE + attention) for event relationship modeling
- World Model (RSSM/Dreamer) for societal state transition prediction
- RL Simulator (PPO) for long-term outcome simulation
- FastAPI backend with PostgreSQL, Redis, Celery
- Next.js 14 frontend with interactive timeline visualization
- Full CI/CD with GitHub Actions
- NPUS-Bench evaluation benchmark (50 counterfactual scenarios)
- Research paper draft (NeurIPS/ICML/ICLR quality)
- Complete documentation suite"

# 4. Add remote origin
git remote add origin https://github.com/yourusername/neural-parallel-universe-simulator.git

# 5. Push
git branch -M main
git push -u origin main
```

---

## Deployment Commands

### Option A: Docker Compose (Fastest)
```bash
cp .env.example .env
# Edit .env with your database/redis URLs
docker compose up --build -d
open http://localhost:3000
```

### Option B: Vercel + Render + Neon (Production)
```bash
# 1. Backend → Render
#    Connect GitHub repo, select /backend, set env vars

# 2. Database → neon.tech
#    Create project, copy DATABASE_URL

# 3. Frontend → Vercel
cd frontend
vercel login
vercel env add NEXT_PUBLIC_API_URL production
vercel --prod
```

---

## Final Live URLs

| Service | URL |
|---------|-----|
| Frontend | `https://neural-parallel-universe.vercel.app` |
| API | `https://neural-parallel-universe-api.render.com` |
| API Docs | `https://neural-parallel-universe-api.render.com/docs` |
| GitHub | `https://github.com/yourusername/neural-parallel-universe-simulator` |
