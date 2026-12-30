# LangGraph Researcher-Writer-Reviewer Workflow

A Python application built with **LangGraph** that models a **Researcher → Writer → Reviewer** pipeline as an explicit state graph with fixed transitions, typed shared state, local **Ollama** inference, structured node logging, and automated unit tests (Course Outcome **CO4 — L4**).

## Workflow Architecture

```mermaid
flowchart LR
    START([START]) --> researcher["researcher"]
    researcher --> writer["writer"]
    writer --> reviewer["reviewer"]
    reviewer --> END([END])
```

Each node receives the typed `WorkflowState`, reads only the fields it needs, invokes the configured Ollama model, logs execution timing and status, and returns **only its own partial state update**:

- **`researcher`**: reads `topic` → returns `{"evidence", "status"}`
- **`writer`**: reads `topic`, `evidence`, `revision_count` → returns `{"draft", "revision_count", "status"}`
- **`reviewer`**: reads `topic`, `evidence`, `draft` → returns `{"feedback", "score", "status"}`

## Shared Typed State (`WorkflowState`)

```python
class WorkflowState(TypedDict):
    topic: str
    evidence: List[str]
    draft: str
    feedback: str
    score: int
    revision_count: int
    status: str
```

## Repository Structure

```text
langgraph-researcher-writer-reviewer/
├── README.md
├── LICENSE
├── .gitignore
├── .env.example
├── requirements.txt
├── src/
│   ├── __init__.py
│   ├── state.py          # TypedDict WorkflowState definition
│   ├── llm.py            # Local Ollama HTTP client + safe JSON parser
│   ├── nodes.py          # researcher_node, writer_node, reviewer_node (+ logging)
│   ├── graph.py          # StateGraph builder with START/END & fixed edges
│   └── main.py           # CLI runner (--topic, --mock, --print-mermaid)
├── scripts/
│   └── export_diagram.py # Exports live Mermaid diagram from compiled graph
├── tests/
│   └── test_workflow.py  # Unit tests (compilation, final state, partial updates)
└── docs/
    └── WORKFLOW_DIAGRAM.md
```

## Quick Start

### 1. Create a Virtual Environment & Install Dependencies
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Start Ollama (Local LLM)
```bash
ollama pull llama3.2:3b
ollama serve
```
*(Optional: copy `.env.example` to `.env` and export `OLLAMA_MODEL` / `OLLAMA_URL` if using another model or endpoint.)*

### 3. Run the Workflow
With your local Ollama model:
```bash
python3 src/main.py --topic "How solar microgrids improve campus energy resilience" --print-mermaid
```
Or run in offline **mock mode** (great for quick demos without Ollama):
```bash
python3 src/main.py --topic "Benefits of stateful AI workflows" --mock
```

### 4. Run Tests
```bash
python3 -m unittest discover -s tests -v
```
*(Or with `pytest` if installed: `pytest -v`.)*

## License

Released under the [MIT License](LICENSE).
