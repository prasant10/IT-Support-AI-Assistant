from rag.service import rebuild_index

if __name__ == "__main__":
    rebuild_index()
    print("OpenAI embedding + FAISS + BM25 index built successfully.")
