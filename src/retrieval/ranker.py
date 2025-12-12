import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from typing import List, Tuple, Dict, Any


class Ranker:
    def __init__(self, embedding_model):
        self.model = embedding_model

    def compute_similarity(self, query_embedding: np.ndarray, candidate_embeddings: np.ndarray) -> np.ndarray:
        """Compute cosine similarity between query and candidates."""
        similarities = cosine_similarity(query_embedding.reshape(1, -1), candidate_embeddings)[0]
        return similarities

    def rank_by_similarity(
        self, 
        query_embedding: np.ndarray, 
        candidates: List[Dict[str, Any]], 
        candidate_texts: List[str],
        top_k: int = 5,
        threshold: float = 0.0
    ) -> List[Tuple[Dict[str, Any], float]]:
        """
        Rank candidates by similarity to query.
        
        Returns list of (candidate, score) tuples.
        """
        if not candidates or not candidate_texts:
            return []
        
        candidate_embeddings = self.model.encode(candidate_texts, convert_to_numpy=True)
        similarities = self.compute_similarity(query_embedding, candidate_embeddings)
        
        # Filter by threshold and get top-k
        ranked = []
        for i, score in enumerate(similarities):
            if score > threshold:
                ranked.append((candidates[i], float(score)))
        
        # Sort by score descending
        ranked.sort(key=lambda x: x[1], reverse=True)
        
        return ranked[:top_k]
