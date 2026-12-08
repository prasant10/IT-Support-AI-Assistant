"""Draw the LangGraph workflow.

    python draw_graph.py

Writes (into ./docs):
  graph.mmd  - Mermaid source (always works; paste into https://mermaid.live or a Markdown file)
  graph.png  - picture (needs internet: rendered through mermaid.ink)
and prints an ASCII version if `grandalf` is installed (pip install grandalf).
No OpenAI call is made; a dummy key is used only so the graph can be imported.
"""
import os
from pathlib import Path

os.environ.setdefault("OPENAI_API_KEY", "not-used-for-drawing")
os.environ.setdefault("CHECKPOINT_PATH", ":memory:")

from agent.graph import graph  # noqa: E402

out = Path("docs")
out.mkdir(exist_ok=True)
drawable = graph.get_graph()

mermaid = drawable.draw_mermaid()
(out / "graph.mmd").write_text(mermaid, encoding="utf-8")
print(f"Saved {out / 'graph.mmd'}")

try:
    (out / "graph.png").write_bytes(drawable.draw_mermaid_png())
    print(f"Saved {out / 'graph.png'}")
except Exception as exc:
    print(f"PNG not created ({type(exc).__name__}: needs internet access to mermaid.ink). Use graph.mmd instead.")

try:
    print(drawable.draw_ascii())
except Exception:
    print("(ASCII view skipped: pip install grandalf to enable it)")
