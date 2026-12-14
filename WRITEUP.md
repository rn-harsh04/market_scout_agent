# Talent Market Scout Agent — Architecture & Design Write-Up

## 1. Architecture: Graph, State, and Hybrid Grounding
The agent is built as an explicit **LangGraph `StateGraph`** backed by a single typed `ScoutState` (`TypedDict`) that separates concerns into five stages: request intake, HITL clarification, search & broadening loop, parallel batch extraction, and structured brief synthesis.

A deliberate design choice is **hybrid LLM + deterministic Python computation**. LLMs excel at fuzzy semantic tasks—detecting ambiguity, generating search title variants, judging posting relevance, and canonicalizing skill variants (`"Postgres"` / `"PostgreSQL"` → `"PostgreSQL"`). However, asking an LLM to compute medians or count skills across 100+ job descriptions leads to silent arithmetic drift. Instead:
- **`Send` parallel batching** fans out postings in chunks of 35 to `analyse_batch`, keeping prompts small even above 200 postings and merging results via an `operator.add` state reducer.
- **`merge_and_compute`** runs purely in Python: it filters to relevant postings, normalizes hourly/daily/monthly pay to annual figures, excludes API-predicted salaries (`salary_is_predicted=True`) from employer disclosure rates, computes exact min/p25/median/p75/max percentiles, and counts each skill **strictly once per posting**.
- **`write_brief`** uses Gemini’s native `json_schema` structured output (`with_structured_output(MarketBrief)`) with retries and a fallback model, constrained to cite exact numbers from `computed_metrics`.

## 2. Human-in-the-Loop (HITL) & Long-Term Memory
- **Step 2 Clarifying Pause**: `assess_clarity` routes via a conditional edge (`route_after_assess`). When role specialty or geographic scope is ambiguous (e.g., *"Engineer, Texas"*), `clarify_with_user` calls `interrupt({"type": "clarification", "questions": ...})` backed by `MemorySaver`. Both the CLI and ReactJS + FastAPI web UI resume execution on the same `thread_id` via `Command(resume=...)`. Clear requests (e.g., *"Data Analyst, Bangalore"*) bypass the pause entirely.
- **Optional Plan Review Pause**: Passing `approve_plan_pause=True` enables a second `interrupt()` in `review_plan` so a CSM can edit title variants or date windows before calling the jobs API.
- **Long-Term Memory (`InMemoryStore`)**: `intake_request` and `write_brief` read/persist user preferences (`currency`, `work_mode`) across separate threads under `("users", user_id)`.

## 3. Failure Modes (What Can Go Wrong & Why)
1. **Truncated Descriptions**: Adzuna’s search endpoint returns ~500-character description snippets rather than full JDs. Niche technical skills listed at the bottom of a posting can be under-counted.
2. **Ambiguous Salary Units**: Some employers post monthly or hourly numbers without writing `"per hour"` or `"/month"` in the snippet. Magnitude heuristics (e.g., treating `< 120,000 INR` as monthly) reduce error but can misclassify unusual part-time or commission roles.
3. **Adzuna Country & Rate Limits**: Unsupported countries default to `us`, and heavy broadening retries can hit `429` rate limits (mitigated with exponential backoff and capped at 2 retries / 5 tool calls per round).
4. **Vague User Answers**: If a user answers `"not sure"` during the pause, the agent avoids re-looping by applying explicit fallback assumptions logged in `RunNotes`.

## 4. What I Would Build Next
1. **Full-JD Enrichment & Cross-API Aggregation**: Fetch full job descriptions (where API terms permit) and combine Adzuna with a second public source (e.g., Remotive / USAJobs) for better international and remote coverage.
2. **Persistent Checkpointer & Store**: Swap `MemorySaver`/`InMemoryStore` for `SqliteSaver`/`PostgresSaver` so paused threads survive server restarts.
3. **Live FX Normalization & Evaluation Harness**: Add daily FX conversion for multi-currency briefs and an automated LangSmith evaluation suite scoring factual alignment between `ComputedMetrics` and `MarketBrief`.
