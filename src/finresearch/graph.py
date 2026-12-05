"""Graphe LangGraph : Planner -> Extractor(RAG) -> Calculator -> Verifier -(reessai)-> Writer."""
from __future__ import annotations

from functools import partial

from langgraph.graph import END, StateGraph

from .agents.calculator import calc_node
from .agents.common import AgentContext, State
from .agents.extractor import extract_node
from .agents.planner import plan_node
from .agents.verifier import route_after_verify, verify_node
from .agents.writer import write_node
from .tools.profiling import PROFILE


def _timed(name, fn):
    def run(state):
        with PROFILE.stage(f"agent.{name}"):
            return fn(state)
    return run


def build_graph(ctx: AgentContext):
    g = StateGraph(State)
    g.add_node("plan", _timed("planner", partial(plan_node, ctx=ctx)))
    g.add_node("extract", _timed("extractor", partial(extract_node, ctx=ctx)))
    g.add_node("calculate", _timed("calculator", partial(calc_node, ctx=ctx)))
    g.add_node("write", _timed("writer", partial(write_node, ctx=ctx)))
    g.set_entry_point("plan")
    g.add_edge("plan", "extract")
    g.add_edge("extract", "calculate")
    if ctx.use_verifier:
        g.add_node("verify", _timed("verifier", partial(verify_node, ctx=ctx)))
        g.add_edge("calculate", "verify")
        g.add_conditional_edges("verify", route_after_verify, {"extract": "extract", "write": "write"})
    else:
        g.add_edge("calculate", "write")
    g.add_edge("write", END)
    return g.compile()


def run_graph(ctx: AgentContext, question: str, scope: dict | None = None) -> State:
    return build_graph(ctx).invoke({"question": question, "scope": scope or {}}, {"recursion_limit": 40})
