"""Print the knowledge-base matches and similarity scores for a question.

    python check_retrieval.py "my vpn will not connect"
    python check_retrieval.py "what is the capital of france"

Use it to pick MIN_RELEVANCE_SCORE in .env: in-domain questions should score above it and
off-topic questions below it.
"""
import sys

from config import MIN_RELEVANCE_SCORE
from rag.service import get_retriever

if __name__ == "__main__":
    query = " ".join(sys.argv[1:]).strip() or input("Question: ").strip()
    hits = get_retriever().search(query, top_k=5, min_score=0.0)
    print(f"Threshold (MIN_RELEVANCE_SCORE) = {MIN_RELEVANCE_SCORE}\n")
    for r in hits:
        verdict = "RELEVANT" if r["score"] >= MIN_RELEVANCE_SCORE else "below threshold"
        print(f"{r['score']:.3f}  {verdict:<15} [{r['ref_id']}] {r['title']}")
    if not hits:
        print("No candidates.")
