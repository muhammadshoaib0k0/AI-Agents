import json
from pathlib import Path

import numpy as np


class VectorStore:
    def __init__(self):
        self.items: list[dict] = []

    def add(self, text: str, embedding: list[float], source: str, item_type: str, metadata: dict | None = None):
        self.items.append(
            {
                "id": len(self.items),
                "text": text,
                "embedding": embedding,
                "source": source,
                "type": item_type,
                "metadata": metadata or {},
            }
        )

    def save(self, path: Path):
        Path(path).write_text(json.dumps(self.items, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "VectorStore":
        store = cls()
        store.items = json.loads(Path(path).read_text(encoding="utf-8"))
        return store

    def search(self, query_embedding: list[float], top_k: int) -> list[dict]:
        """Brute-force cosine similarity: this is the whole 'retrieval' step in RAG,
        no index or database needed at this scale."""
        if not self.items:
            return []

        matrix = np.array([item["embedding"] for item in self.items])
        query = np.array(query_embedding)

        matrix_norms = np.linalg.norm(matrix, axis=1)
        query_norm = np.linalg.norm(query)
        similarities = (matrix @ query) / (matrix_norms * query_norm)

        top_k = min(top_k, len(self.items))
        top_indices = np.argsort(similarities)[::-1][:top_k]

        return [{**self.items[i], "score": float(similarities[i])} for i in top_indices]
