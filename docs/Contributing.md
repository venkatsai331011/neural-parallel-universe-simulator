# Contributing to Neural Parallel Universe Simulator

We welcome contributions! Here's how to get started.

## Development Setup

```bash
# Fork and clone
git clone https://github.com/yourusername/neural-parallel-universe-simulator
cd neural-parallel-universe-simulator

# Backend
cd backend
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp ../.env.example .env

# Frontend
cd ../frontend
npm install

# Start services
docker compose up postgres redis -d
cd ../backend && uvicorn main:app --reload --port 8000
cd ../frontend && npm run dev
```

## Running Tests

```bash
# Backend unit tests
cd backend && pytest tests/unit/ -v

# Backend integration tests
cd backend && pytest tests/integration/ -v

# ML model tests
pytest ml/tests/ -v

# Frontend
cd frontend && npm run lint && npm run type-check
```

## Pull Request Guidelines

1. Branch from `develop`: `git checkout -b feat/my-feature develop`
2. Write tests for new functionality
3. Ensure all tests pass before submitting
4. Add entries to CHANGELOG.md
5. Keep PRs focused — one feature or fix per PR

## Code Style

- Python: Black formatter, isort imports, type hints required
- TypeScript: ESLint + Prettier
- Commit messages: Conventional Commits format (`feat:`, `fix:`, `docs:`)

## Areas for Contribution

- Additional intervention types
- New historical data sources
- Improved causal weight learning
- Country-specific models
- UI improvements and visualizations
- Documentation and examples
