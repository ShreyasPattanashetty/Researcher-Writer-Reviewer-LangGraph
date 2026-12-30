#!/usr/bin/env python3
"""Print the compiled LangGraph workflow diagram in Mermaid format."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.graph import build_workflow_graph


def main() -> None:
    app = build_workflow_graph()
    mermaid = app.get_graph().draw_mermaid()
    print(mermaid)


if __name__ == "__main__":
    main()
