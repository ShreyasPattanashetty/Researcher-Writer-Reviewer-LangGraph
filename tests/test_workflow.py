"""Unit tests confirming the LangGraph workflow compiles and reaches its final state."""

import json
import unittest

from src.graph import build_workflow_graph, create_initial_state
from src.nodes import researcher_node, reviewer_node, writer_node


def fake_researcher(_system: str, _user: str) -> str:
    return json.dumps({
        "evidence": [
            "LangGraph models agent steps as explicit graph nodes.",
            "TypedDict defines a strict shared state schema.",
            "Fixed edges enforce deterministic Researcher -> Writer -> Reviewer execution."
        ]
    })


def fake_writer(_system: str, _user: str) -> str:
    return "LangGraph workflows coordinate specialized nodes over a shared typed state."


def fake_reviewer(_system: str, _user: str) -> str:
    return json.dumps({
        "score": 8,
        "feedback": "Accurate, concise, and faithful to the evidence."
    })


class TestResearcherWriterReviewerGraph(unittest.TestCase):
    def test_graph_compiles(self):
        app = build_workflow_graph(
            researcher_llm=fake_researcher,
            writer_llm=fake_writer,
            reviewer_llm=fake_reviewer,
        )
        self.assertIsNotNone(app)
        nodes = set(app.get_graph().nodes.keys())
        self.assertTrue({"researcher", "writer", "reviewer"}.issubset(nodes))

    def test_end_to_end_reaches_final_state(self):
        app = build_workflow_graph(
            researcher_llm=fake_researcher,
            writer_llm=fake_writer,
            reviewer_llm=fake_reviewer,
        )
        initial = create_initial_state("Benefits of stateful AI workflows")
        final_state = app.invoke(initial)

        self.assertEqual(final_state["topic"], "Benefits of stateful AI workflows")
        self.assertEqual(len(final_state["evidence"]), 3)
        self.assertIn("LangGraph workflows", final_state["draft"])
        self.assertEqual(final_state["revision_count"], 1)
        self.assertEqual(final_state["score"], 8)
        self.assertTrue(len(final_state["feedback"]) > 0)
        self.assertEqual(final_state["status"], "completed")

    def test_nodes_return_only_their_own_updates(self):
        state = create_initial_state("Graph execution")

        r_update = researcher_node(state, llm_fn=fake_researcher)
        self.assertEqual(set(r_update.keys()), {"evidence", "status"})
        state.update(r_update)

        w_update = writer_node(state, llm_fn=fake_writer)
        self.assertEqual(set(w_update.keys()), {"draft", "revision_count", "status"})
        state.update(w_update)

        rev_update = reviewer_node(state, llm_fn=fake_reviewer)
        self.assertEqual(set(rev_update.keys()), {"feedback", "score", "status"})
        state.update(rev_update)

        self.assertEqual(state["status"], "completed")


if __name__ == "__main__":
    unittest.main()
