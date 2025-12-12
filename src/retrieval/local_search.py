import json
import pickle
from typing import List, Dict, Any, Optional
import numpy as np
import networkx as nx
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

from .ranker import Ranker
from .embedding_cache import EmbeddingCache


class LocalGraphSearch:
    """
    Implements Equation 4 from SemRAG paper:
    D_retrieved = Top_k({v ∈ V, g ∈ G | sim(v, Q+H) > τ_e ∧ sim(g, v) > τ_d})
    
    Local search retrieves relevant entities and their associated chunks.
    """
    
    def __init__(
        self,
        graph: nx.Graph,
        chunks: List[Dict[str, Any]],
        entities_data: Dict[str, Any],
        tau_e: float = 0.3,
        tau_d: float = 0.3,
        embed_model: str = "all-MiniLM-L6-v2",
        use_cache: bool = True,
    ):
        self.graph = graph
        self.chunks = chunks
        self.entities_data = entities_data
        self.tau_e = tau_e
        self.tau_d = tau_d
        
        self.model = SentenceTransformer(embed_model)
        self.ranker = Ranker(self.model)
        
        # Create chunk lookup
        self.chunk_dict = {chunk["id"]: chunk for chunk in chunks}
        
        # Load embedding cache if available
        self.use_cache = use_cache
        self.cache = None
        if use_cache:
            self.cache = EmbeddingCache()
            if self.cache.load_cache():
                print("⚡ Using embedding cache for faster queries")
            else:
                print("⚠️  Cache not available, will compute embeddings on-the-fly")
                self.cache = None

    def search(
        self, 
        query: str, 
        history: Optional[str] = None,
        top_k: int = 5
    ) -> Dict[str, Any]:
        """
        Perform local graph search.
        
        Args:
            query: User question
            history: Optional conversation history
            top_k: Number of results to return
            
        Returns:
            Dictionary with retrieved entities and chunks
        """
        # Combine query with history (Q + H in equation)
        search_text = query
        if history:
            search_text = f"{history} {query}"
        
        query_embedding = self.model.encode([search_text], convert_to_numpy=True)[0]
        
        # Step 1: Find relevant entities (sim(v, Q+H) > τ_e)
        entity_texts = list(self.entities_data.keys())
        entity_candidates = [{"name": name, "data": data} for name, data in self.entities_data.items()]
        
        relevant_entities = self.ranker.rank_by_similarity(
            query_embedding,
            entity_candidates,
            entity_texts,
            top_k=top_k * 2,  # Get more entities to find related chunks
            threshold=self.tau_e
        )
        
        # Step 2: For each relevant entity, get associated chunks (sim(g, v) > τ_d)
        retrieved_chunks = []
        seen_chunk_ids = set()
        
        for entity_info, entity_score in relevant_entities:
            entity_name = entity_info["name"]
            chunk_ids = entity_info["data"].get("chunks", [])
            
            # Compute entity embedding once for this entity
            entity_embedding = self.model.encode([entity_name], convert_to_numpy=True)[0]
            
            # Get chunk texts
            for chunk_id in chunk_ids:
                if chunk_id in seen_chunk_ids:
                    continue
                    
                chunk = self.chunk_dict.get(chunk_id)
                if not chunk:
                    continue
                
                # Compute chunk-entity relevance (sim(g, v) > τ_d)
                # Use cache if available
                if self.cache and chunk_id in self.cache.cache:
                    chunk_embedding = self.cache.get_embedding(chunk_id)
                else:
                    chunk_embedding = self.model.encode([chunk["text"]], convert_to_numpy=True)[0]
                
                chunk_entity_sim = cosine_similarity(
                    chunk_embedding.reshape(1, -1),
                    entity_embedding.reshape(1, -1)
                )[0][0]
                
                if chunk_entity_sim > self.tau_d:
                    retrieved_chunks.append({
                        "chunk": chunk,
                        "entity": entity_name,
                        "entity_score": entity_score,
                        "chunk_entity_score": float(chunk_entity_sim),
                    })
                    seen_chunk_ids.add(chunk_id)
        
        # Sort by combined score and return top-k
        retrieved_chunks.sort(
            key=lambda x: x["entity_score"] * x["chunk_entity_score"],
            reverse=True
        )
        
        return {
            "query": query,
            "entities": [{"name": e[0]["name"], "score": e[1]} for e in relevant_entities[:top_k]],
            "chunks": retrieved_chunks[:top_k],
            "method": "local_graph_rag"
        }


if __name__ == "__main__":
    # Test local search
    with open("data/processed/knowledge_graph.pkl", "rb") as f:
        graph = pickle.load(f)
    
    with open("data/processed/chunks.json", "r", encoding="utf-8") as f:
        chunks = json.load(f)
    
    with open("data/processed/entities_relationships.json", "r", encoding="utf-8") as f:
        entities_data = json.load(f)["entities"]
    
    searcher = LocalGraphSearch(graph, chunks, entities_data, tau_e=0.2, tau_d=0.2)
    
    test_query = "What did Dr. Ambedkar say about caste system?"
    results = searcher.search(test_query, top_k=3)
    
    print(f"Query: {results['query']}")
    print(f"\n✅ Found {len(results['entities'])} relevant entities:")
    for ent in results['entities']:
        print(f"   - {ent['name']} (score: {ent['score']:.3f})")
    
    print(f"\n✅ Retrieved {len(results['chunks'])} chunks")
