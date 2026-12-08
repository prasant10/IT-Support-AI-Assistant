import re
import numpy as np
from rank_bm25 import BM25Okapi
_TOKEN = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9_.+-]*")


def tokenize(text: str) -> list[str]:
    return [t.lower() for t in _TOKEN.findall(text or "")]


class BM25Retriever:
    def __init__(self, documents: list[dict]):
        self.documents = documents
        self.index = BM25Okapi([tokenize(d["text"]) for d in documents])

    def search(self, query: str, k: int) -> list[int]:
        scores = self.index.get_scores(tokenize(query))
        return [int(i) for i in np.argsort(scores)[::-1][:k] if scores[i] > 0]
