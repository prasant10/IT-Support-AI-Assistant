import faiss
import numpy as np


class FaissVectorStore:
    def __init__(self, dimension: int):
        self.index = faiss.IndexFlatIP(dimension)

    def add(self, vectors: list[list[float]]):
        matrix = np.asarray(vectors, dtype="float32")
        if matrix.ndim != 2:
            raise ValueError("Expected a 2D embedding matrix")
        faiss.normalize_L2(matrix)
        self.index.add(matrix)

    def search(self, vector: list[float], k: int):
        query = np.asarray([vector], dtype="float32")
        faiss.normalize_L2(query)
        return self.index.search(query, k)

    def similarity(self, vector: list[float], idx: int) -> float:
        """Cosine similarity between the query and the stored vector at position idx."""
        query = np.asarray([vector], dtype="float32")
        faiss.normalize_L2(query)
        return float(np.dot(query[0], self.index.reconstruct(int(idx))))

    def save(self, path):
        faiss.write_index(self.index, str(path))

    @classmethod
    def load(cls, path):
        obj = cls.__new__(cls)
        obj.index = faiss.read_index(str(path))
        return obj
