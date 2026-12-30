# Workflow Diagram

The LangGraph application uses a **typed shared state (`WorkflowState`)** and **fixed edges** connecting three specialized agent nodes from `START` to `END`.

## Mermaid Graph

```mermaid
flowchart TD
    START([START]) --> researcher["researcher\n(updates: evidence, status)"]
    researcher --> writer["writer\n(updates: draft, revision_count, status)"]
    writer --> reviewer["reviewer\n(updates: feedback, score, status)"]
    reviewer --> END([END])
```

## ASCII Overview

```text
  [START]
     │
     ▼
  researcher  ──► returns { evidence, status="researched" }
     │
     ▼
   writer     ──► returns { draft, revision_count, status="drafted" }
     │
     ▼
  reviewer    ──► returns { feedback, score, status="completed" }
     │
     ▼
   [END]
```

## State Ownership Matrix

| Node | Reads from `WorkflowState` | Returns (Updates Only) |
|------|----------------------------|------------------------|
| `researcher` | `topic` | `evidence`, `status` |
| `writer` | `topic`, `evidence`, `revision_count` | `draft`, `revision_count`, `status` |
| `reviewer` | `topic`, `evidence`, `draft` | `feedback`, `score`, `status` |

## Regenerating the Diagram from Code

Once `langgraph` is installed, you can print the live Mermaid definition directly from the compiled graph:

```bash
python3 scripts/export_diagram.py
```
