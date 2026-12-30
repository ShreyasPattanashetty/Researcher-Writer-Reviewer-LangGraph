"""Typed shared state definition for the Researcher-Writer-Reviewer graph."""

from typing import List, TypedDict


class WorkflowState(TypedDict):
    """Shared state passed through each node in the LangGraph workflow.

    Each node reads only the fields it needs and returns a partial dictionary
    containing only the fields it updates.
    """

    topic: str
    evidence: List[str]
    draft: str
    feedback: str
    score: int
    revision_count: int
    status: str
