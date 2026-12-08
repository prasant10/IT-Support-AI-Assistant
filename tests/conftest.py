"""Test setup: no OpenAI key or network is needed. Paths point to a temp folder so the tests never
touch the real SQLite / FAISS files. This runs before any project module reads its configuration."""
import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
_tmp = Path(tempfile.mkdtemp(prefix="itsupport_tests_"))
os.environ.setdefault("OPENAI_API_KEY", "test-key-not-used")
os.environ["DATABASE_PATH"] = str(_tmp / "it_support.db")
os.environ["CHECKPOINT_PATH"] = ":memory:"
os.environ["VECTOR_STORE_PATH"] = str(_tmp / "faiss")
