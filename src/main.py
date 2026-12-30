"""CLI entrypoint to run the LangGraph Researcher-Writer-Reviewer workflow."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

# Allow running directly as: python3 src/main.py ...
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.graph import build_workflow_graph, create_initial_state


def configure_logging(verbose: bool = True) -> None:
    level = logging.INFO if verbose else logging.WARNING
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )


def mock_researcher_llm(_system: str, user: str) -> str:
    topic = user.replace("Topic:", "").strip()
    return json.dumps({
        "evidence": [
            f"{topic} organizes complex steps into explicit, traceable stages.",
            "Typed shared state ensures each component reads and updates predictable fields.",
            "Fixed graph edges enforce deterministic execution order from start to end.",
            "Structured logging simplifies debugging and performance inspection."
        ]
    })


def mock_writer_llm(_system: str, user: str) -> str:
    return (
        "State-driven workflows bring explicit structure to multi-stage AI applications. "
        "By modeling each responsibility—researching evidence, drafting an answer, and "
        "reviewing output quality—as an independent node connected by fixed edges, developers "
        "gain clear visibility into execution order and data flow. A typed shared state acts "
        "as a contract between nodes so each stage updates only its assigned fields, making "
        "the pipeline easier to test, audit, and extend over time."
    )


def mock_reviewer_llm(_system: str, _user: str) -> str:
    return json.dumps({
        "score": 9,
        "feedback": "Clear, concise, well-grounded in the gathered evidence, and logically structured."
    })


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run the LangGraph Researcher-Writer-Reviewer workflow."
    )
    parser.add_argument(
        "--topic",
        required=True,
        help="Topic to research, write about, and review.",
    )
    parser.add_argument(
        "--mock",
        action="store_true",
        help="Use deterministic mock responses instead of calling local Ollama.",
    )
    parser.add_argument(
        "--print-mermaid",
        action="store_true",
        help="Print the compiled LangGraph Mermaid diagram before running.",
    )
    args = parser.parse_args()

    configure_logging()

    if args.mock:
        app = build_workflow_graph(
            researcher_llm=mock_researcher_llm,
            writer_llm=mock_writer_llm,
            reviewer_llm=mock_reviewer_llm,
        )
    else:
        app = build_workflow_graph()

    if args.print_mermaid:
        print("=== Graph Diagram (Mermaid) ===")
        print(app.get_graph().draw_mermaid())
        print()

    initial_state = create_initial_state(args.topic)
    final_state = app.invoke(initial_state)

    print("\n" + "=" * 60)
    print("FINAL WORKFLOW STATE (JSON)")
    print("=" * 60)
    print(json.dumps(final_state, indent=2, ensure_ascii=False))

    print("\n" + "=" * 60)
    print("GENERATED ANSWER")
    print("=" * 60)
    print(final_state["draft"])
    print(f"\nScore: {final_state['score']}/10 | Revisions: {final_state['revision_count']} | Status: {final_state['status']}")
    print(f"Feedback: {final_state['feedback']}")


if __name__ == "__main__":
    main()
