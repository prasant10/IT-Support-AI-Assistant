import threading
from rag.hybrid_retriever import HybridRetriever

_instance = None
_lock = threading.Lock()


def get_retriever():
    global _instance
    if _instance is None:
        with _lock:
            if _instance is None:
                _instance = HybridRetriever()
    return _instance


def rebuild_index():
    get_retriever().refresh()
