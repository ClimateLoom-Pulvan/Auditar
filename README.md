# Pulvan Auditar

Pulvan Auditar is a model explanation and decision audit prototype for credit decisions. It includes a FastAPI service, an audit-ready storage model, a SHAP-based explainer, a Claude narrative generator, and a mock sklearn RandomForest credit model.

## Project structure

- `infra/docker-compose.yml` - Docker Compose entrypoint for the API service.
- `requirements.txt` - Python dependencies for the application.
- `storage/schema.sql` - SQLite schema for credit decisions.
- `storage/models.py` - SQLAlchemy storage model and database initialization.
- `core/explainer.py` - SHAP KernelExplainer wrapper for model-agnostic explanations.
- `core/tracer.py` - Decorator-based execution tracing.
- `api/main.py` - FastAPI application with prediction endpoint.
- `narrative/generator.py` - Anthropic Claude API narrative generation.
- `demo/mock_model.py` - Simple RandomForest credit model.
- `demo/simulate.py` - Batch simulation of 100 credit decisions.

## Quickstart

1. Set your Anthropic API key in the environment:

```bash
export ANTHROPIC_API_KEY="your_api_key_here"
```

2. Start the service with Docker Compose:

```bash
docker-compose -f infra/docker-compose.yml up
```

3. Open the API at `http://localhost:8000`.

4. Check the health endpoint:

```bash
curl http://localhost:8000/health
```

5. Send a sample prediction request:

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"applicant_name":"Taylor Smith","income":75000,"credit_score":680,"age":35,"existing_debt":12000}'
```

## Local simulation

Run the simulation script to generate 100 mock decisions:

```bash
python demo/simulate.py
```
