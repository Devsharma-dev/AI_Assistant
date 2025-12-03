# app/vector_store.py
import os
import faiss
import numpy as np
import pickle
from sentence_transformers import SentenceTransformer
from typing import List, Dict, Any

import os
from sentence_transformers import SentenceTransformer

MODEL_NAME = "all-mpnet-base-v2"

print(f"--- RAG Model Pre-Download ---")
print(f"Attempting to load and download the Sentence Transformer model: {MODEL_NAME}")
print("This may take several minutes depending on your network speed, but only happens once.")

try:
    # This initializes the model, forcing the download if it's not present
    model = SentenceTransformer(MODEL_NAME)
    print(f"\n✅ Successfully loaded and cached model: {MODEL_NAME}")
    print("Your environment is now ready.")
    print("You can now safely restart your Uvicorn server.")

except Exception as e:
    print("\n❌ An error occurred during model loading:")
    print(e)
    print("Check your internet connection and ensure the 'sentence-transformers' library is installed correctly.")
class VectorStore:
    """
    Simple FAISS + metadata management.
    Persists index to disk and metadata (list of dicts) to pickle.
    """
    def __init__(self, persist_path="data", embedding_model_name=MODEL_NAME):
        os.makedirs(persist_path, exist_ok=True)
        self.persist_path = persist_path
        self.index_path = os.path.join(persist_path, "faiss.index")
        self.meta_path = os.path.join(persist_path, "meta.pkl")
        self.model = SentenceTransformer(embedding_model_name)
        self.dim = self.model.get_sentence_embedding_dimension()

        # load or init
        if os.path.exists(self.index_path) and os.path.exists(self.meta_path):
            self._load()
        else:
            self.index = faiss.IndexFlatIP(self.dim)  # inner product search (cosine after normalize)
            self.metadata = []  # list of dicts: {file_name, chunk_id, text}
            self._save()

    def _save(self):
        faiss.write_index(self.index, self.index_path)
        with open(self.meta_path, "wb") as f:
            pickle.dump(self.metadata, f)

    def _load(self):
        self.index = faiss.read_index(self.index_path)
        with open(self.meta_path, "rb") as f:
            self.metadata = pickle.load(f)

    def _normalize(self, vectors: np.ndarray) -> np.ndarray:
        # convert to unit vectors for cosine similarity using inner product
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        norms[norms == 0] = 1e-9
        return vectors / norms

    def add_chunks(self, chunks: List[str], file_name: str):
        if not chunks: 
            return 0

        embeddings = self.model.encode(chunks, show_progress_bar=False, convert_to_numpy=True)
        embeddings = self._normalize(embeddings.astype('float32'))
        cur_count = len(self.metadata)
        self.index.add(embeddings)
        # append metadata
        for i, chunk in enumerate(chunks):
            self.metadata.append({
                "file_name": file_name,
                "chunk_id": cur_count + i,
                "text": chunk
            })
        self._save()
        return len(chunks)

    def search(self, query: str, top_k: int = 3):
        q_emb = self.model.encode([query], convert_to_numpy=True)
        q_emb = self._normalize(q_emb.astype('float32'))
        if self.index.ntotal == 0:
            return []
        D, I = self.index.search(q_emb, top_k)
        # D: inner product scores
        results = []
        for score, idx in zip(D[0], I[0]):
            if idx < 0 or idx >= len(self.metadata):
                continue
            meta = self.metadata[idx]
            results.append({
                "score": float(score),
                "file_name": meta["file_name"],
                "chunk_id": meta["chunk_id"],
                "text": meta["text"]
            })
        return results

    def clear(self):
        self.index = faiss.IndexFlatIP(self.dim)
        self.metadata = []
        self._save()
