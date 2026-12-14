"""FastAPI backend serving the LangGraph Talent Market Scout Agent and React SPA."""

from __future__ import annotations

import os
import uuid
from functools import lru_cache
from pathlib import Path
from typing import Any

import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from langgraph.checkpoint.memory import MemorySaver
from langgraph.store.memory import InMemoryStore
from langgraph.types import Command
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool

from market_scout.config import (
    HIGH_PAY_DISCLOSURE_THRESHOLD,
    HIGH_VOLUME_THRESHOLD,
    MEDIUM_PAY_DISCLOSURE_THRESHOLD,
    MEDIUM_VOLUME_THRESHOLD,
    get_settings,
)
from market_scout.graph.workflow import build_scout_graph


class RunStartRequest(BaseModel):
    """Payload to start a new Market Scout run."""

    role: str = Field(..., min_length=1, description="Target job title or role")
    location: str = Field(..., min_length=1, description="Target city, state, or country")
    seniority: str | None = None
    work_mode: str | None = None
    currency: str | None = None
    user_id: str = "csm_default"
    approve_plan_pause: bool = False


class RunResumeRequest(BaseModel):
    """Payload to resume an interrupted LangGraph thread."""

    payload: dict[str, Any] = Field(default_factory=dict)


class RunResponse(BaseModel):
    """Unified run status response for React UI."""

    thread_id: str
    status: str  # "paused" | "completed"
    interrupt: dict[str, Any] | None = None
    brief: dict[str, Any] | None = None
    brief_markdown: str | None = None
    computed_metrics: dict[str, Any] | None = None
    search_plan: dict[str, Any] | None = None
    assumptions: list[str] = Field(default_factory=list)
    api_warnings: list[str] = Field(default_factory=list)
    retry_count: int = 0


@lru_cache(maxsize=1)
def get_graph():
    """Return a singleton compiled graph backed by MemorySaver and InMemoryStore."""
    return build_scout_graph(checkpointer=MemorySaver(), store=InMemoryStore())


def _extract_interrupt_payload(graph, config: dict) -> dict[str, Any] | None:
    snapshot = graph.get_state(config)
    interrupts = getattr(snapshot, "interrupts", None)
    if interrupts:
        return interrupts[0].value
    for task in getattr(snapshot, "tasks", ()) or ():
        task_interrupts = getattr(task, "interrupts", None)
        if task_interrupts:
            return task_interrupts[0].value
    return None


def _build_run_response(graph, thread_id: str) -> RunResponse:
    config = {"configurable": {"thread_id": thread_id}}
    snapshot = graph.get_state(config)
    values = dict(getattr(snapshot, "values", None) or {})
    interrupt_payload = _extract_interrupt_payload(graph, config)

    if interrupt_payload is not None:
        return RunResponse(
            thread_id=thread_id,
            status="paused",
            interrupt=interrupt_payload,
            search_plan=values.get("search_plan"),
            assumptions=list(values.get("assumptions") or []),
            api_warnings=list(values.get("api_warnings") or []),
            retry_count=int(values.get("retry_count") or 0),
        )

    return RunResponse(
        thread_id=thread_id,
        status="completed",
        brief=values.get("brief"),
        brief_markdown=values.get("brief_markdown"),
        computed_metrics=values.get("computed_metrics"),
        search_plan=values.get("search_plan"),
        assumptions=list(values.get("assumptions") or []),
        api_warnings=list(values.get("api_warnings") or []),
        retry_count=int(values.get("retry_count") or 0),
    )


def _resolve_static_dir() -> Path | None:
    env_dir = os.getenv("MARKET_SCOUT_STATIC_DIR", "").strip()
    candidates = [
        Path(env_dir) if env_dir else None,
        Path(__file__).resolve().parents[2] / "frontend" / "dist",
        Path.cwd() / "frontend" / "dist",
    ]
    for path in candidates:
        if path and (path / "index.html").is_file():
            return path
    return None


def create_app() -> FastAPI:
    """Create and configure the FastAPI application."""
    application = FastAPI(
        title="Talent Market Scout API",
        version="0.1.0",
        description="FastAPI backend for the LangGraph Talent Market Scout Agent.",
    )

    cors_raw = os.getenv(
        "CORS_ORIGINS",
        "http://localhost:5173,http://127.0.0.1:5173,http://localhost:3000",
    )
    allow_origins = [o.strip() for o in cors_raw.split(",") if o.strip()]
    application.add_middleware(
        CORSMiddleware,
        allow_origins=allow_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @application.get("/api/health")
    def health() -> dict[str, Any]:
        cfg = get_settings()
        return {
            "status": "ok",
            "model": cfg.gemini_model,
            "fallback_model": cfg.gemini_fallback_model,
            "gemini_configured": bool(cfg.google_api_key),
            "adzuna_configured": bool(cfg.adzuna_app_id and cfg.adzuna_app_key),
            "thresholds": {
                "high_volume": HIGH_VOLUME_THRESHOLD,
                "medium_volume": MEDIUM_VOLUME_THRESHOLD,
                "high_pay_disclosure": HIGH_PAY_DISCLOSURE_THRESHOLD,
                "medium_pay_disclosure": MEDIUM_PAY_DISCLOSURE_THRESHOLD,
            },
        }

    @application.post("/api/runs", response_model=RunResponse)
    async def start_run(body: RunStartRequest) -> RunResponse:
        role = body.role.strip()
        location = body.location.strip()
        if not role or not location:
            raise HTTPException(status_code=400, detail="Both role and location are required.")

        graph = get_graph()
        thread_id = str(uuid.uuid4())
        config = {"configurable": {"thread_id": thread_id}}
        initial_input = {
            "user_id": (body.user_id or "csm_default").strip(),
            "role": role,
            "location": location,
            "seniority": body.seniority.strip() if body.seniority else None,
            "work_mode": body.work_mode.strip() if body.work_mode else None,
            "currency": body.currency.strip().upper() if body.currency else None,
            "approve_plan_pause": body.approve_plan_pause,
        }

        try:
            await run_in_threadpool(graph.invoke, initial_input, config)
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"Agent execution failed: {exc}") from exc

        return _build_run_response(graph, thread_id)

    @application.post("/api/runs/{thread_id}/resume", response_model=RunResponse)
    async def resume_run(thread_id: str, body: RunResumeRequest) -> RunResponse:
        graph = get_graph()
        config = {"configurable": {"thread_id": thread_id}}
        snapshot = graph.get_state(config)
        if not getattr(snapshot, "values", None) and _extract_interrupt_payload(graph, config) is None:
            raise HTTPException(status_code=404, detail="Run thread not found.")

        try:
            await run_in_threadpool(graph.invoke, Command(resume=body.payload), config)
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"Failed to resume run: {exc}") from exc

        return _build_run_response(graph, thread_id)

    @application.get("/api/runs/{thread_id}", response_model=RunResponse)
    def get_run(thread_id: str) -> RunResponse:
        graph = get_graph()
        config = {"configurable": {"thread_id": thread_id}}
        snapshot = graph.get_state(config)
        if not getattr(snapshot, "values", None) and _extract_interrupt_payload(graph, config) is None:
            raise HTTPException(status_code=404, detail="Run thread not found.")
        return _build_run_response(graph, thread_id)

    static_dir = _resolve_static_dir()
    if static_dir is not None:
        assets_dir = static_dir / "assets"
        if assets_dir.is_dir():
            application.mount("/assets", StaticFiles(directory=str(assets_dir)), name="assets")

        @application.get("/{full_path:path}", include_in_schema=False)
        def serve_spa(full_path: str):
            if full_path.startswith("api/"):
                raise HTTPException(status_code=404, detail="API endpoint not found.")
            candidate = (static_dir / full_path).resolve()
            if full_path and candidate.is_file() and candidate.is_relative_to(static_dir.resolve()):
                return FileResponse(str(candidate))
            return FileResponse(str(static_dir / "index.html"))

    return application


app = create_app()


def main() -> None:
    port = int(os.getenv("PORT", "8000"))
    uvicorn.run("market_scout.api:app", host="0.0.0.0", port=port, reload=False)


if __name__ == "__main__":
    main()
