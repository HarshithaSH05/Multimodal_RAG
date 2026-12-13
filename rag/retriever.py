import faiss
import numpy as np
from sentence_transformers import SentenceTransformer
from functools import lru_cache

from config import EMBED_MODEL, TOP_K


@lru_cache(maxsize=1)
def get_embedder():
    """Load the embedding model only when the first document or query needs it."""
    return SentenceTransformer(EMBED_MODEL)

class VectorStore:
    def __init__(self, dim=384):
        self.index = faiss.IndexFlatL2(dim)
        self.texts = []
        self.metadata = []

    def add(self, embeddings, texts, metadata=None):
        embeddings = np.asarray(embeddings, dtype="float32")
        if embeddings.ndim != 2 or embeddings.shape[1] != self.index.d:
            raise ValueError(f"Expected embeddings with shape (n, {self.index.d}).")
        if len(embeddings) != len(texts):
            raise ValueError("The number of embeddings must match the number of text chunks.")
        if metadata is not None and len(metadata) != len(texts):
            raise ValueError("The number of metadata records must match the number of text chunks.")
        if not len(texts):
            return
        self.index.add(embeddings)
        self.texts.extend(texts)
        self.metadata.extend(metadata or [{} for _ in texts])

    def clear(self):
        self.index.reset()
        self.texts.clear()
        self.metadata.clear()

    def remove_source(self, source):
        """Remove all passages belonging to one source while keeping other vectors."""
        keep = [i for i, metadata in enumerate(self.metadata) if metadata.get("source") != source]
        if len(keep) == len(self.metadata):
            return

        vectors = np.vstack([self.index.reconstruct(i) for i in keep]) if keep else None
        self.index.reset()
        if vectors is not None:
            self.index.add(vectors)
        self.texts = [self.texts[i] for i in keep]
        self.metadata = [self.metadata[i] for i in keep]

    def search_records(self, q_embed, k=5, source_filter=None):
        if k <= 0 or self.index.ntotal == 0:
            return []
        if source_filter is not None and not source_filter:
            return []

        count = self.index.ntotal if source_filter is not None else min(self.index.ntotal, k)
        distances, indices = self.index.search(q_embed, count)
        records = []
        for distance, index in zip(distances[0], indices[0]):
            if index < 0 or index >= len(self.texts):
                continue
            metadata = self.metadata[index]
            if source_filter is not None and metadata.get("source") not in source_filter:
                continue
            records.append({
                "text": self.texts[index],
                "metadata": metadata,
                "score": float(1 / (1 + distance)),
            })
            if len(records) == k:
                break
        return records

    def search(self, q_embed, k=5):
        records = self.search_records(q_embed, k=k)
        results = [record["text"] for record in records]
        confidence = records[0]["score"] if records else 0.0
        return results, confidence


# Global vector store
vector_store = VectorStore()

def retrieve_documents(query, threshold=0.35, store=None):
    records = retrieve_records(query, store=store or vector_store, threshold=threshold)
    return "\n\n".join(record["text"] for record in records)


def retrieve_records(query, store=None, source_filter=None, k=TOP_K, threshold=0.2):
    """Return ranked chunks with source metadata for evidence-first answers."""
    store = store or vector_store
    if store.index.ntotal == 0:
        return []

    query_embedding = get_embedder().encode([query]).astype("float32")
    records = store.search_records(query_embedding, k=k, source_filter=source_filter)
    return [record for record in records if record["score"] >= threshold]
