"""CLI runner. Demonstrates pause/resume: interrupts come back as result['__interrupt__']; we collect the
answer and resume the SAME thread with Command(resume=...)."""
import argparse
import json
import uuid

from langgraph.types import Command

from .graph import build_graph


def run(request: str, answers: list[str] | None = None, approve_plan: bool = False,
        out_dir: str | None = None, user_id: str = "default", verbose=True):
    graph = build_graph()
    cfg = {"configurable": {"thread_id": str(uuid.uuid4())}, "max_concurrency": 2}
    state = {"raw_request": request,
             "options": {"require_plan_approval": approve_plan, "out_dir": out_dir, "user_id": user_id}}
    scripted = iter(answers or [])
    res = graph.invoke(state, cfg)
    while res.get("__interrupt__"):
        payload = res["__interrupt__"][0].value
        if payload["type"] == "clarify":
            if verbose: print("\nI need a bit more information:")
            ans = []
            for q in payload["questions"]:
                a = next(scripted, None)
                if a is None: a = input(f"  ? {q}\n  > ")
                elif verbose: print(f"  ? {q}\n  > {a}   (scripted)")
                ans.append(a)
            res = graph.invoke(Command(resume=ans), cfg)
        else:
            if verbose: print("\nProposed search plan:\n" + json.dumps(payload["plan"], indent=2))
            a = next(scripted, None)
            if a is None: a = input("Press Enter to approve, or type changes: ")
            res = graph.invoke(Command(resume=a), cfg)
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Talent Market Scout")
    ap.add_argument("request", help='e.g. "Data Analyst, Bangalore"')
    ap.add_argument("--answers", nargs="*", help="scripted answers for clarifying questions (non-interactive runs)")
    ap.add_argument("--approve-plan", action="store_true", help="pause to approve/edit the search plan")
    ap.add_argument("--out", help="output directory")
    ap.add_argument("--user-id", default="default", help="user profile ID for cross-run Store preferences")
    a = ap.parse_args()
    r = run(a.request, a.answers, a.approve_plan, a.out, a.user_id)
    print("\n" + r["markdown"] + f"\n\nSaved to {r['output_paths']['dir']}")
