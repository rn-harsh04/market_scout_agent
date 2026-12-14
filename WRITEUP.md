# Talent Market Scout Agent — Design Write-Up

## Architecture

I built the agent as a LangGraph `StateGraph` rather than putting the whole task in one prompt. The graph makes the main decisions visible: whether to ask for clarification, when to broaden a search, and when to move on to the brief.

The typed `ScoutState` carries the request and user preferences, clarification questions and answers, the search plan, fetched and deduplicated postings, retry count and API warnings, batch results, computed metrics, and final brief. The graph is split into nodes for intake, clarity assessment, clarification, search planning, fetching, broadening, analysis, metric calculation, and brief writing.

I use the LLM for tasks that need judgment, such as assessing ambiguity, proposing search terms, and extracting relevant skills. The Adzuna search is exposed as a LangChain `@tool` and bound to the model. For arithmetic, I use Python: it deduplicates results, normalizes usable salaries to annual figures, calculates percentiles, and counts each skill at most once per posting. Postings are sent to parallel analysis batches of 35. The final brief uses Pydantic models and is rendered as JSON and Markdown.

## Human-in-the-loop

If the role or location is unclear—for example, “Engineer, Texas”—the graph routes to a node that calls LangGraph `interrupt()` with up to three questions. `MemorySaver` checkpoints the run, so the CLI or web UI can resume the same thread with `Command(resume=...)` and the user’s answers. Clear requests skip this pause. If an answer is vague, the agent records an assumption rather than repeatedly asking the same question.

There is also an optional second pause where a user can review or edit the search plan before the jobs API is called. An `InMemoryStore` remembers currency and work-mode preferences between runs while the process is alive. It is not durable storage: a service restart clears it, along with paused runs.

## Failure modes and limitations

The results are only as complete as the source data. Adzuna coverage varies by country, and its short descriptions can omit skills that appear later in a full job ad. The LLM can also misclassify relevance or miss a skill, especially for niche roles.

Salary figures need particular care. Some listings do not state whether pay is hourly, monthly, or annual, so the agent uses text cues and currency-specific heuristics. Those assumptions can be wrong. Sparse salary disclosure makes percentiles unstable; mixed currencies are not converted with live exchange rates. The brief flags these limitations, but it should not be treated as a definitive compensation survey.

The search broadens at most twice when volume is low. Adzuna timeouts, rate limits, and other API errors are reported as run warnings, but retries cannot guarantee that enough relevant jobs will be available. In-memory checkpointing also means an interrupted run cannot be relied on to survive a service restart.

## What I would build next

First, I would add persistent checkpointing and storage so runs and preferences survive deployments. I would then add another permitted jobs source and a tested currency-conversion step. Finally, I would build an evaluation set for relevance, skill extraction, salary normalization, and whether every claim in the brief matches the computed metrics.
