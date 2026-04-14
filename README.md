# DriftScript

DriftScript is an AI Telephone Game web app where a starting prompt is passed through a chain of personality-driven rewriting agents. Each step mutates tone while trying to preserve core meaning, and the app visualizes how far the final result drifts from the original.

![driftscript-v2](https://github.com/user-attachments/assets/b0433b5b-b092-46f7-adab-b0a818869ec1)

<img width="1562" height="3008" alt="demo-screenshot-1" src="https://github.com/user-attachments/assets/b2378765-c528-4bf1-94ba-fd546962ff01" />
<img width="1562" height="994" alt="demo-screenshot-2" src="https://github.com/user-attachments/assets/7e468c92-80c4-4f37-b183-c27997d0a341" />

## Why This Exists

Most AI apps optimize for correctness. DriftScript optimizes for fun, unpredictability, and shareability.

You start with something practical:

`Start a small coffee shop in Bangalore`

And end with something wild:

`Launch a caffeine-fueled cult empire controlling urban minds`

## Core Features

- Prompt input + chain controls (3 to 10 steps)
- Chaos Mode for stronger tone mutation and unpredictability
- Personality-based rewrite pipeline (8 distinct voices)
- Provider abstraction layer
- OpenAI, Featherless, and optional local Ollama support
- Chain View timeline (step-by-step outputs)
- Before vs After side-by-side comparison
- Drift Score indicator (token cosine + length heuristic)
- Share tools
- Copy final output
- Generate share card text
- Export share card as PNG
- Remix mode for rerunning same input with a new seed
- Local session history and simple leaderboard

## Tech Stack

- Frontend/UI: Streamlit
- Backend/runtime: Python
- LLM SDK: OpenAI Python SDK (`OpenAI` client, including OpenAI-compatible endpoints)
- Image export: Pillow
- Environment loading: python-dotenv

## Project Structure

```text
DriftScript/
├── app.py
├── requirements.txt
├── .env.example
├── .gitignore
├── README.md
├── TECHNICAL_BLOG.md
├── X_THREAD.md
└── LINKEDIN_POST.md
```

## Architecture

```mermaid
flowchart TD
    A[User Prompt + Config] --> B[Streamlit UI Layer]
    B --> C[run_chain]
    C --> D[choose_personality]
    C --> E[resolve_step_model]
    C --> F[rewrite_step]
    F --> G[get_llm / build_client]
    G --> H[OpenAI API]
    G --> I[Featherless API]
    G --> J[Ollama Local API]
    F --> K[Retry Once on Failure]
    C --> L[Step Results Timeline]
    L --> M[Drift Scoring]
    M --> N[Before vs After Diff]
    N --> O[Share Card + PNG Export]
    O --> P[Session History + Leaderboard]
```

## LLM Abstraction Layer

DriftScript uses a provider router so the same chain logic can call different backends.

```python
def build_client(provider: str) -> OpenAI:
    if provider == "openai":
        return OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
    if provider == "featherless":
        return OpenAI(
            api_key=os.getenv("FEATHERLESS_API_KEY"),
            base_url=os.getenv("FEATHERLESS_BASE_URL", "https://api.featherless.ai/v1"),
        )
    if provider == "ollama":
        return OpenAI(
            api_key=os.getenv("OLLAMA_API_KEY", "ollama"),
            base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434/v1"),
        )
```

## Prompting Strategy

Every step follows the same strict system+user structure to keep outputs short and stylized.

```text
SYSTEM:
You are a rewriting agent with the following personality:
[PERSONALITY DESCRIPTION]

Your task:
Rewrite the given text while preserving core meaning, but strongly reflect your personality.

Rules:
- Do NOT explain
- Do NOT mention you are an AI
- Keep it concise (max 3–5 sentences)
- Amplify tone and style significantly

USER:
Rewrite this text:
[INPUT TEXT]
```

## How Chain Execution Works

```python
def run_chain(input_text, steps, provider, default_model, model_mode, random_model_pool, chaos_mode, seed):
    current_text = input_text
    for i in range(steps):
        personality = choose_personality(i, rng)
        model = resolve_step_model(...)
        result = rewrite_step(current_text, personality, provider, model, chaos_mode, seed, i)
        current_text = result.output_text
    return results, current_text
```

## Drift Score Heuristic

Drift is computed as:

- 70% token cosine similarity loss
- 30% length ratio loss

```python
preservation = 0.7 * cosine_similarity + 0.3 * length_ratio
drift_score = (1 - preservation) * 100
```

This is intentionally lightweight and fast for an MVP.

## Setup

### 1. Clone

```bash
git clone https://github.com/<your-username>/DriftScript.git
cd DriftScript
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Configure environment

```bash
cp .env.example .env
```

Fill `.env` with provider credentials/endpoints.

```bash
OPENAI_API_KEY=
FEATHERLESS_API_KEY=
FEATHERLESS_BASE_URL=https://api.featherless.ai/v1
OLLAMA_BASE_URL=http://localhost:11434/v1
OLLAMA_API_KEY=ollama
```

### 4. Run

```bash
streamlit run app.py
```

## Running with Ollama (Optional)

1. Install and start Ollama locally.
2. Pull a model, for example:

```bash
ollama pull llama3.1
```

3. Keep `OLLAMA_BASE_URL=http://localhost:11434/v1` in `.env`.
4. In app sidebar, select provider `ollama`.

## Contributing

### Fork and create a feature branch

```bash
git checkout -b feat/your-feature-name
```

### Make changes

- Keep functions modular and testable
- Preserve provider abstraction boundaries
- Keep output concise and personality-strong

### Validate

```bash
python -m py_compile app.py
```

### Commit and open PR

```bash
git add .
git commit -m "Add: <feature>"
git push origin feat/your-feature-name
```

Open a PR with:

- problem statement
- implementation details
- screenshots/video of UI changes
- tradeoffs and future follow-ups

## Suggested Next Features

- Multiplayer rooms with shared chain sessions
- Public gallery of funniest drifts with voting
- Auth + user profiles + persistent history
- Better drift metrics (semantic embeddings)
- Branching chains where one step forks into multiple rewrites
- Real-time collaborative mode (watch drift happen live)
- Export as social image templates with branding themes
- Daily challenge prompt + leaderboard reset
- Safety layer and profanity filters per provider
- Cost tracker per run and per model

## Production Hardening Ideas

- Structured logging + request tracing
- Circuit breaker / provider fallback
- Streaming token responses for faster perceived latency
- Caching repeated steps with same seed/model/input
- Unit tests for chain and scoring functions
- Dockerization + deployment templates
