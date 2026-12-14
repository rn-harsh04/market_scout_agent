"""Interactive CLI runner for the Talent Market Scout Agent."""

from __future__ import annotations

import argparse
import json
import uuid
from pathlib import Path
from typing import Any

from langgraph.types import Command

from market_scout.graph.workflow import build_scout_graph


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


def _prompt_for_interrupt(payload: dict[str, Any]) -> Any:
    itype = payload.get("type")
    if itype == "clarification":
        print("\n[HITL Pause] The agent needs clarification before searching:")
        questions = payload.get("questions") or []
        answers: list[str] = []
        for idx, q in enumerate(questions, start=1):
            ans = input(f"  Q{idx}: {q}\n  > ").strip()
            answers.append(ans)
        return {"answers": answers}

    if itype == "plan_review":
        plan = payload.get("search_plan") or {}
        print("\n[HITL Pause] Review proposed Search Plan:")
        print(json.dumps(plan, indent=2))
        choice = input("Press Enter to approve, or type new comma-separated title variants: ").strip()
        if choice:
            variants = [v.strip() for v in choice.split(",") if v.strip()]
            return {"title_variants": variants}
        return {"approved": True}

    raw = input(f"\n[HITL Pause] Input required ({payload}): ").strip()
    return raw


def run_scout_session(
    role: str,
    location: str,
    seniority: str | None = None,
    work_mode: str | None = None,
    currency: str | None = None,
    user_id: str = "cli_user",
    approve_plan_pause: bool = False,
    out_dir: Path | None = None,
    preset_answers: list[str] | None = None,
) -> dict[str, Any]:
    """Run a full Talent Market Scout session, handling HITL interrupts."""
    graph = build_scout_graph()
    config = {"configurable": {"thread_id": str(uuid.uuid4())}}

    initial_input = {
        "user_id": user_id,
        "role": role,
        "location": location,
        "seniority": seniority,
        "work_mode": work_mode,
        "currency": currency,
        "approve_plan_pause": approve_plan_pause,
    }

    print(f"Starting Talent Market Scout for '{role}' in '{location}'...")
    for event in graph.stream(initial_input, config=config, stream_mode="updates"):
        for node_name in event:
            if node_name != "__interrupt__":
                print(f"  -> Completed step: {node_name}")

    while True:
        payload = _extract_interrupt_payload(graph, config)
        if payload is None:
            break
        if preset_answers is not None and payload.get("type") == "clarification":
            resume_val = {"answers": preset_answers}
            print("\n[HITL Pause] Questions asked:")
            for idx, q in enumerate(payload.get("questions") or [], start=1):
                ans = preset_answers[idx - 1] if idx - 1 < len(preset_answers) else ""
                print(f"  Q{idx}: {q} -> {ans}")
        else:
            resume_val = _prompt_for_interrupt(payload)

        for event in graph.stream(Command(resume=resume_val), config=config, stream_mode="updates"):
            for node_name in event:
                if node_name != "__interrupt__":
                    print(f"  -> Completed step: {node_name}")

    final_state = graph.get_state(config).values
    brief_dict = final_state.get("brief") or {}
    brief_md = final_state.get("brief_markdown") or ""

    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "brief.json").write_text(json.dumps(brief_dict, indent=2), encoding="utf-8")
        (out_dir / "brief.md").write_text(brief_md, encoding="utf-8")
        questions = final_state.get("clarifying_questions") or []
        answers = final_state.get("clarification_answers") or []
        run_log_lines = [
            f"# Sample Run: {role} — {location}",
            "",
            "## Input",
            f"- **Role:** {role}",
            f"- **Location:** {location}",
            f"- **Seniority:** {seniority or 'Not specified'}",
            f"- **Work mode:** {work_mode or 'Not specified'}",
            "",
            "## Clarifying Pause (HITL)",
        ]
        if questions:
            for idx, q in enumerate(questions, start=1):
                ans = answers[idx - 1] if idx - 1 < len(answers) else ""
                run_log_lines.append(f"- **Q{idx}:** {q}")
                run_log_lines.append(f"  - **Answer:** {ans}")
        else:
            run_log_lines.append("- None (request was clear; went straight through).")
        (out_dir / "run_log.md").write_text("\n".join(run_log_lines) + "\n", encoding="utf-8")
        print(f"\nSaved outputs to {out_dir}")

    return final_state


def main() -> None:
    parser = argparse.ArgumentParser(description="Talent Market Scout Agent CLI")
    parser.add_argument("--role", required=True, help="Target role title (e.g. 'Data Analyst')")
    parser.add_argument("--location", required=True, help="Target location (e.g. 'Bangalore')")
    parser.add_argument("--seniority", default=None, help="Optional seniority (e.g. 'Senior')")
    parser.add_argument("--work-mode", default=None, help="Optional work mode (remote/hybrid/onsite)")
    parser.add_argument("--currency", default=None, help="Optional target currency (e.g. USD, INR)")
    parser.add_argument("--user-id", default="cli_user", help="User ID for Store preferences")
    parser.add_argument("--review-plan", action="store_true", help="Pause to review search plan before fetching")
    parser.add_argument("--out-dir", type=Path, default=None, help="Directory to save brief.md, brief.json, run_log.md")

    args = parser.parse_args()
    final_state = run_scout_session(
        role=args.role,
        location=args.location,
        seniority=args.seniority,
        work_mode=args.work_mode,
        currency=args.currency,
        user_id=args.user_id,
        approve_plan_pause=args.review_plan,
        out_dir=args.out_dir,
    )
    print("\n" + "=" * 72)
    print(final_state.get("brief_markdown", ""))


if __name__ == "__main__":
    main()
