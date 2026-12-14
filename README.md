# Talent Market Scout Agent

A human-in-the-loop (HITL) AI agent built with **LangGraph** and **LangChain** (Gemini + Adzuna Jobs API) that turns a hiring request into an evidence-backed Talent Market Brief (JSON + Markdown) for Customer Success Managers and recruiting teams.

## What It Does

1. **Typed Intake & Long-Term Memory (`intake_request`)**: Captures role, location, and optional seniority, work mode, and currency into a typed `ScoutState`, hydrating saved user preferences (e.g., currency, work mode) across threads via LangGraph `InMemoryStore`.
2. **Ambiguity Gate & HITL Pause (`assess_clarity` → `clarify_with_user`)**: Evaluates whether the request is specific enough. If ambiguous (e.g., *"Engineer, Texas"*), pauses execution via `interrupt()`, shows 1–3 targeted questions, and resumes on the same `thread_id` via `Command(resume=...)` in both the CLI and ReactJS + FastAPI UI. Clear requests (e.g., *"Data Analyst, Bangalore"*) skip the pause.
3. **Tool-Calling Search & Broadening Loop (`plan_search` → `fetch_postings` → `broaden_search`)**: Generates a structured `SearchPlan` (with an optional second `review_plan` pause), invokes an LLM bound to the `@tool search_jobs` Adzuna API tool, deduplicates listings, and retries broadening up to **2 times** if fewer than 15 relevant postings are found.
4. **Parallel Batch Extraction (`Send` API) + Exact Python Math (`analyse_batch` → `merge_and_compute`)**: Splits up to 350 postings into parallel batches of 35 via LangGraph `Send`, filters out irrelevant postings, normalizes skills and pay period hints, and computes exact medians, middle-50% IQR, employer counts, and once-per-posting skill frequencies in Python.
5. **Structured Market Brief (`write_brief`)**: Produces a Pydantic `MarketBrief` (and deterministic Markdown rendering) with explicit confidence tags, hiring outlook, recommendations, and run notes.

## Graph Architecture

```text
START ─▶ intake_request ─▶ assess_clarity
                                │
             ┌───(ambiguous)────┴────(clear)───┐
             ▼                                 ▼
     clarify_with_user                   plan_search
       (interrupt)                             │
             └───────────────────┬─────────────┘
                                 ▼
                    [optional: review_plan (interrupt)]
                                 │
                                 ▼
                           fetch_postings ◀──────┐
                           (@tool search_jobs)   │
                                 │               │
                 ┌───────────────┼───────────────┘
                 │ (<15 & retries < 2)
                 ▼
           broaden_search
                 │
                 ▼ (enough, or 2 retries used)
        dispatch via Send ──▶ analyse_batch (parallel) ──▶ merge_and_compute ──▶ write_brief ──▶ END
```

## Confidence Thresholds

| Tag | Volume Threshold (Insights & Skills) | Pay Disclosure Threshold | Meaning |
| :--- | :--- | :--- | :--- |
| **High** | ≥ 30 relevant postings | ≥ 10 employer-disclosed salaries | Safe to share directly with clients |
| **Medium** | 10–29 relevant postings | 4–9 employer-disclosed salaries | Share with sample-size caveat |
| **Low** | < 10 relevant postings | < 4 employer-disclosed salaries | Directional only |

## Setup

### 1. Create Environment & Install
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

### 2. Configure API Keys
Copy `.env.example` to `.env` and fill in your credentials (never commit `.env`):
```bash
cp .env.example .env
```
Required variables:
- `GOOGLE_API_KEY`: Gemini API key from [Google AI Studio](https://aistudio.google.com/app/apikey) (or a Vertex AI Express Mode key with `aiplatform.googleapis.com` enabled).
- `ADZUNA_APP_ID` and `ADZUNA_APP_KEY`: Free developer credentials from [developer.adzuna.com](https://developer.adzuna.com/).

## How to Run

### CLI (Interactive)
```bash
# Clear request (runs straight through)
market-scout --role "Data Analyst" --location "Bangalore"

# Ambiguous request (triggers Step 2 HITL pause)
market-scout --role "Engineer" --location "Texas"

# Optional second pause to review/edit search plan + save output artifacts
market-scout --role "Backend Python Engineer" --location "London" --review-plan --out-dir ./my_brief
```

### Web UI (Plain React.js + FastAPI)
The repository includes a plain ReactJS frontend (`frontend/`) served by FastAPI (`src/market_scout/api.py`).

#### Option A: Single-Server Mode
```bash
cd frontend && npm install && npm run build && cd ..
market-scout-api
```
Then open `http://localhost:8000`.

#### Option B: Run with Docker
Build and run the same multi-stage image used by Render:
```bash
docker build -t talent-market-scout .
docker run --rm --env-file .env -e PORT=8000 -p 8000:8000 talent-market-scout
```
Then open `http://localhost:8000`. The `.dockerignore` excludes local environment files and the assessment PDF from the build context; credentials are supplied at container runtime, not baked into the image.

#### Option C: Local Dev Mode (Hot Reload)
Terminal 1 (FastAPI backend on port 8000):
```bash
source .venv/bin/activate
uvicorn market_scout.api:app --reload --port 8000
```
Terminal 2 (Vite + ReactJS dev server on port 5173):
```bash
cd frontend
npm install
npm run dev
```
Then open `http://localhost:5173`.

### Deploy on Render with Docker (Single Web Service)
A `render.yaml` Blueprint and multi-stage `Dockerfile` are included at the repo root. Render builds the Vite frontend with Node, installs the Python application, and serves both from one container.
- **Dockerfile:** `Dockerfile` (Python 3.12.8 + Node 22.14)
- **Health Check Path:** `/api/health`
- **Environment Variables:** Set `GOOGLE_API_KEY`, `ADZUNA_APP_ID`, and `ADZUNA_APP_KEY` in the Render dashboard. Do not add credentials to the Dockerfile or repository.

### Tests
```bash
pytest -v
```

## Sample Runs
Pre-generated runs live in `samples/`:
- `samples/clear_data_analyst_bangalore/` — clear request going straight through without a pause.
- `samples/ambiguous_engineer_texas/` — ambiguous request demonstrating the Step 2 clarifying pause and resume.

## Known Limitations
- **Adzuna country coverage & snippet truncation**: Adzuna supports a fixed set of countries (`us`, `in`, `gb`, `ca`, `au`, `de`, etc.) and returns truncated job description snippets (~500 chars), which can omit skills listed deeper in full job descriptions.
- **Salary normalization**: Postings without explicit pay-period keywords rely on currency-specific magnitude heuristics (e.g., hourly vs. monthly vs. annual), and Adzuna-predicted salaries (`salary_is_predicted=1`) are excluded from employer disclosure rates.
- **No cross-currency FX conversion**: Mixed-currency results within a single search are labeled with the dominant currency rather than live FX-converted.
