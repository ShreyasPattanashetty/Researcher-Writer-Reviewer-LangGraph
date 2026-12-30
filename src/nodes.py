"""Agent node functions: Researcher, Writer, and Reviewer.

Each node reads only relevant fields from WorkflowState, logs execution status,
invokes the configured Ollama model, and returns ONLY its own state updates.
"""

from __future__ import annotations

import logging
import time
from typing import Any, Callable, Dict, List

from .llm import OllamaClient, parse_json_safely
from .state import WorkflowState

logger = logging.getLogger("langgraph_workflow")

LLMCallable = Callable[[str, str], str]


def _default_llm(json_mode: bool = False) -> LLMCallable:
    client = OllamaClient(json_mode=json_mode)
    return client.generate


def researcher_node(
    state: WorkflowState,
    llm_fn: LLMCallable | None = None,
) -> Dict[str, Any]:
    """Gather structured key facts/evidence for the given topic."""
    node_name = "researcher"
    start = time.perf_counter()
    topic = state.get("topic", "").strip()
    logger.info("[START] node=%s | topic=%r", node_name, topic)

    if not topic:
        raise ValueError("WorkflowState.topic must be a non-empty string.")

    call_llm = llm_fn or _default_llm(json_mode=True)
    system_prompt = (
        "You are a concise research analyst. Gather 3 to 5 accurate, factual bullet points "
        "about the topic. Respond ONLY with a valid JSON object containing one key: "
        '{"evidence": ["point 1", "point 2", "point 3"]}.'
    )
    user_prompt = f"Topic: {topic}"

    raw_output = call_llm(system_prompt, user_prompt)
    parsed = parse_json_safely(raw_output)

    evidence: List[str]
    if parsed and isinstance(parsed.get("evidence"), list):
        evidence = [str(item).strip() for item in parsed["evidence"] if str(item).strip()]
    else:
        # Safe fallback: split non-empty lines if the model ignored JSON formatting
        evidence = [
            line.lstrip("-*•0123456789. ").strip()
            for line in raw_output.splitlines()
            if line.strip()
        ][:5]

    elapsed = time.perf_counter() - start
    updates: Dict[str, Any] = {
        "evidence": evidence,
        "status": "researched",
    }
    logger.info(
        "[DONE]  node=%s | status=%s | evidence_items=%d | elapsed=%.2fs | updated_keys=%s",
        node_name,
        updates["status"],
        len(evidence),
        elapsed,
        sorted(updates.keys()),
    )
    return updates


def writer_node(
    state: WorkflowState,
    llm_fn: LLMCallable | None = None,
) -> Dict[str, Any]:
    """Draft a clear, structured explanation using topic and collected evidence."""
    node_name = "writer"
    start = time.perf_counter()
    topic = state.get("topic", "")
    evidence = state.get("evidence", [])
    prior_revisions = int(state.get("revision_count", 0))
    logger.info(
        "[START] node=%s | evidence_items=%d | prior_revisions=%d",
        node_name,
        len(evidence),
        prior_revisions,
    )

    call_llm = llm_fn or _default_llm(json_mode=False)
    evidence_block = "\n".join(f"- {item}" for item in evidence)
    system_prompt = (
        "You are a clear, objective technical writer. Write a concise, well-structured "
        "answer (150-250 words) grounded strictly in the provided evidence. "
        "Do not invent unsupported statistics."
    )
    user_prompt = f"Topic: {topic}\n\nEvidence:\n{evidence_block}"

    draft = call_llm(system_prompt, user_prompt).strip()
    elapsed = time.perf_counter() - start
    updates: Dict[str, Any] = {
        "draft": draft,
        "revision_count": prior_revisions + 1,
        "status": "drafted",
    }
    logger.info(
        "[DONE]  node=%s | status=%s | draft_chars=%d | revision_count=%d | elapsed=%.2fs | updated_keys=%s",
        node_name,
        updates["status"],
        len(draft),
        updates["revision_count"],
        elapsed,
        sorted(updates.keys()),
    )
    return updates


def reviewer_node(
    state: WorkflowState,
    llm_fn: LLMCallable | None = None,
) -> Dict[str, Any]:
    """Evaluate the draft for clarity, completeness, and accuracy; score 1-10."""
    node_name = "reviewer"
    start = time.perf_counter()
    topic = state.get("topic", "")
    evidence = state.get("evidence", [])
    draft = state.get("draft", "")
    logger.info("[START] node=%s | draft_chars=%d", node_name, len(draft))

    call_llm = llm_fn or _default_llm(json_mode=True)
    evidence_block = "\n".join(f"- {item}" for item in evidence)
    system_prompt = (
        "You are a careful editor and reviewer. Evaluate the draft against the topic and "
        "evidence. Respond ONLY with a valid JSON object containing: "
        '{"score": <integer 1-10>, "feedback": "<concise constructive review>"}.'
    )
    user_prompt = (
        f"Topic: {topic}\n\nEvidence:\n{evidence_block}\n\nDraft:\n{draft}"
    )

    raw_output = call_llm(system_prompt, user_prompt)
    parsed = parse_json_safely(raw_output)

    score = 0
    feedback = raw_output.strip()
    if parsed:
        raw_score = parsed.get("score")
        try:
            score = max(1, min(10, int(raw_score)))
        except (TypeError, ValueError):
            score = 0
        if isinstance(parsed.get("feedback"), str) and parsed["feedback"].strip():
            feedback = parsed["feedback"].strip()

    elapsed = time.perf_counter() - start
    updates: Dict[str, Any] = {
        "feedback": feedback,
        "score": score,
        "status": "completed",
    }
    logger.info(
        "[DONE]  node=%s | status=%s | score=%d | elapsed=%.2fs | updated_keys=%s",
        node_name,
        updates["status"],
        score,
        elapsed,
        sorted(updates.keys()),
    )
    return updates
