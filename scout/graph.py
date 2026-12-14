from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

from . import nodes as n
from .state import ScoutState
from .store import default_store


def build_graph(checkpointer=None, store=None):
    g = StateGraph(ScoutState)
    for name in ["intake", "clarify", "plan", "plan_review", "fetch", "broaden", "analyse_batch", "merge", "write_brief", "finalize"]:
        g.add_node(name, getattr(n, name))

    g.add_edge(START, "intake")
    g.add_conditional_edges("intake", n.route_after_intake, {"clarify": "clarify", "plan": "plan"})   # decision 1
    g.add_edge("clarify", "intake")                                   # re-parse with the answers
    g.add_conditional_edges("plan", n.route_after_plan, {"plan_review": "plan_review", "fetch": "fetch"})
    g.add_edge("plan_review", "fetch")
    g.add_conditional_edges("fetch", n.route_after_fetch, ["broaden", "analyse_batch", "merge"])       # decision 2 (+Send fan-out)
    g.add_edge("broaden", "fetch")                                    # retry loop (bounded by state.retries)
    g.add_edge("analyse_batch", "merge")
    g.add_edge("merge", "write_brief")
    g.add_edge("write_brief", "finalize")
    g.add_edge("finalize", END)
    return g.compile(checkpointer=checkpointer or MemorySaver(), store=store or default_store())
