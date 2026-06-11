# Deployment Guide

## Overview

The Neural Parallel Universe Simulator deploys across multiple services:

| Component | Platform | Purpose |
|-----------|----------|---------|
| Frontend | Vercel | Next.js web app |
| Backend API | Render / Railway | FastAPI server |
| Database | Neon PostgreSQL | Persistent storage |
| Cache | Upstash Redis | Simulation cache |
| Models | Hugging Face Hub | Model weights |
| Object Storage | AWS S3 | Large datasets |

---

## Prerequisites

```bash
# Required tools
node 20+
python 3.11+
docker + docker compose
vercel cli: npm i -g vercel
render cli: npm i -g @render/cli
```

---

## Environment Variables

Create `.env` in the project root:

```env
# Backend
SECRET_KEY=<generate: openssl rand -hex 32>
DATABASE_URL=postgresql+asyncpg://user:pass@host:5432/npus
REDIS_URL=redis://default:token@host:6379

# AWS (optional for model storage)
AWS_ACCESS_KEY_ID=
AWS_SECRET_ACCESS_KEY=
AWS_REGION=us-east-1
S3_BUCKET_NAME=neural-parallel-universe-models

# World Bank API (optional, for live data)
WORLD_BANK_API_KEY=

# Frontend
NEXT_PUBLIC_API_URL=https://your-backend.render.com
```

---

## Option A: Docker Compose (Local/Self-hosted)

```bash
# Clone repo
git clone https://github.com/yourusername/neural-parallel-universe-simulator
cd neural-parallel-universe-simulator

# Copy env
cp .env.example .env
# Edit .env with your values

# Start all services
docker compose up --build -d

# Check status
docker compose ps

# View logs
docker compose logs -f backend

# Run database migrations
docker compose exec backend alembic upgrade head

# Access
# Frontend: http://localhost:3000
# API docs: http://localhost:8000/docs
# Grafana:  http://localhost:3001
```

---

## Option B: Production Deployment

### 1. Database — Neon PostgreSQL

```bash
# 1. Create account at neon.tech
# 2. Create project "neural-parallel-universe"
# 3. Copy the connection string:
#    postgresql://user:password@ep-xxx.us-east-1.aws.neon.tech/npus?sslmode=require

# Run migrations against Neon
DATABASE_URL=<neon_url> alembic upgrade head
```

### 2. Backend — Render

```bash
# 1. Connect GitHub repo to Render
# 2. New Web Service → select /backend directory
# 3. Build command:
pip install -r requirements.txt

# 4. Start command:
uvicorn main:app --host 0.0.0.0 --port $PORT --workers 2

# 5. Set environment variables in Render dashboard:
#    DATABASE_URL, REDIS_URL, SECRET_KEY, etc.

# OR use render.yaml (included in repo)
render deploy --service neural-parallel-universe-api
```

**render.yaml:**
```yaml
services:
  - type: web
    name: neural-parallel-universe-api
    env: python
    rootDir: backend
    buildCommand: pip install -r requirements.txt
    startCommand: uvicorn main:app --host 0.0.0.0 --port $PORT --workers 2
    envVars:
      - key: DATABASE_URL
        sync: false
      - key: REDIS_URL
        sync: false
      - key: SECRET_KEY
        generateValue: true
```

### 3. Frontend — Vercel

```bash
cd frontend

# Install Vercel CLI
npm i -g vercel

# Login
vercel login

# Deploy
vercel --prod

# Set environment variables
vercel env add NEXT_PUBLIC_API_URL production
# Enter: https://your-backend.render.com
```

### 4. Redis — Upstash

```bash
# 1. Create account at upstash.com
# 2. Create Redis database
# 3. Copy REST URL and token
# 4. Add to environment variables:
#    REDIS_URL=rediss://default:<token>@<host>:6379
```

---

## CI/CD (GitHub Actions)

The `.github/workflows/ci.yml` pipeline:

1. **On PR** → runs tests (backend, ML, frontend)
2. **On push to main** → builds Docker images, pushes to GHCR
3. **Deploys** → triggers Render deploy + Vercel deploy

### Required GitHub Secrets

```
RENDER_API_KEY          = <from Render dashboard>
RENDER_STAGING_SERVICE_ID = <service ID>
VERCEL_TOKEN            = <from Vercel dashboard>
VERCEL_ORG_ID           = <your org ID>
VERCEL_PROJECT_ID       = <project ID>
```

---

## Model Storage — Hugging Face

```bash
# Install huggingface_hub
pip install huggingface_hub

# Login
huggingface-cli login

# Push trained models
python -c "
from huggingface_hub import HfApi
api = HfApi()
api.upload_folder(
    folder_path='./checkpoints',
    repo_id='yourusername/neural-parallel-universe-models',
    repo_type='model'
)
"

# Update backend config to pull from HF
MODEL_REGISTRY_PATH=https://huggingface.co/yourusername/neural-parallel-universe-models
```

---

## Monitoring — Grafana + Prometheus

```bash
# Start monitoring stack
docker compose -f docker-compose.monitoring.yml up -d

# Access
# Prometheus: http://localhost:9090
# Grafana:    http://localhost:3001 (admin/admin)

# Import dashboards from monitoring/grafana/dashboards/
```

---

## Health Checks

```bash
# Backend health
curl https://your-backend.render.com/health/

# API docs
open https://your-backend.render.com/docs

# Quick simulation test
curl -X POST https://your-backend.render.com/api/v1/simulate/quick \
  -H "Content-Type: application/json" \
  -d '{
    "name": "Test",
    "intervention_type": "technology",
    "intervention_year": 1950,
    "intervention_description": "The internet was invented in 1950",
    "magnitude": 0.85
  }'
```

---

## Git Commands

```bash
# Initialize repository
git init
git add .
git commit -m "feat: initial commit — Neural Parallel Universe Simulator v1.0"

# Add remote
git remote add origin https://github.com/yourusername/neural-parallel-universe-simulator.git

# Push
git branch -M main
git push -u origin main
```

---

## Final Live URLs

After deployment:

- **Frontend**: `https://neural-parallel-universe.vercel.app`
- **Backend API**: `https://neural-parallel-universe-api.render.com`
- **API Docs**: `https://neural-parallel-universe-api.render.com/docs`
- **Grafana**: Your self-hosted instance
