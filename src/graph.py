"""LangGraph StateGraph builder with fixed Researcher -> Writer -> Reviewer edges."""

from __future__ import annotations

from functools import partial
from typing import Optional

from langgraph.graph import END, START, StateGraph

from .nodes import LLMCallable, researcher_node, reviewer_node, writer_node
from .state import WorkflowState


def build_workflow_graph(
    researcher_llm: Optional[LLMCallable] = None,
    writer_llm: Optional[LLMCallable] = None,
    reviewer_llm: Optional[LLMCallable] = None,
):
    """Compile and return the fixed linear LangGraph workflow.

    Edges:
        START -> researcher -> writer -> reviewer -> END
    """
    graph = StateGraph(WorkflowState)

    graph.add_node(
        "researcher",
        partial(researcher_node, llm_fn=researcher_llm) if researcher_llm else researcher_node,
    )
    graph.add_node(
        "writer",
        partial(writer_node, llm_fn=writer_llm) if writer_llm else writer_node,
    )
    graph.add_node(
        "reviewer",
        partial(reviewer_node, llm_fn=reviewer_llm) if reviewer_llm else reviewer_node,
    )

    graph.add_edge(START, "researcher")
    graph.add_edge("researcher", "writer")
    graph.add_edge("writer", "reviewer")
    graph.add_edge("reviewer", END)

    return graph.compile()


def create_initial_state(topic: str) -> WorkflowState:
    """Create a clean, typed initial WorkflowState dictionary."""
    return {
        "topic": topic.strip(),
        "evidence": [],
        "draft": "",
        "feedback": "",
        "score": 0,
        "revision_count": 0,
        "status": "initialized",
    }
