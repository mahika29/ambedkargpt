"""
Global Graph Search - uses community summaries for broader retrieval
"""
from typing import Dict, Any, Optional, List
import numpy as np
import networkx as nx
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

from .ranker import Ranker


class GlobalGraphSearch:
    """
    Implements community-based retrieval from SemRAG paper.
    Uses community summaries to find relevant thematic chunks.
    """
    
    def __init__(
        self,
        community_summaries: List[Dict[str, Any]],
        chunks: List[Dict[str, Any]],
        entities_data: Dict[str, Any],
        embed_model: str = "all-MiniLM-L6-v2",
        tau_c: float = 0.3,
    ):
        self.community_summaries = community_summaries
        self.chunks = chunks
        self.entities_data = entities_data
        self.tau_c = tau_c
        
        self.model = SentenceTransformer(embed_model)
        self.ranker = Ranker(self.model)
        
        # Create chunk lookup
        self.chunk_dict = {chunk["id"]: chunk for chunk in chunks}
    
    def search(
        self, 
        query: str, 
        history: Optional[str] = None,
        top_k_communities: int = 3,
        top_k_chunks: int = 5
    ) -> Dict[str, Any]:
        """
        Perform global graph search using community summaries.
        
        Args:
            query: User question
            history: Optional conversation history
            top_k_communities: Number of communities to retrieve
            top_k_chunks: Number of chunks to return
            
        Returns:
            Dictionary with retrieved communities and chunks
        """
        # Combine query with history
        search_text = query
        if history:
            search_text = f"{history} {query}"
        
        query_embedding = self.model.encode([search_text], convert_to_numpy=True)[0]
        
        # Step 1: Find relevant communities
        community_texts = []
        for summary in self.community_summaries:
            if isinstance(summary, dict) and "summary" in summary:
                community_texts.append(summary["summary"])
            elif isinstance(summary, str):
                community_texts.append(summary)
            else:
                community_texts.append(str(summary))
        
        relevant_communities = self.ranker.rank_by_similarity(
            query_embedding,
            self.community_summaries,
            community_texts,
            top_k=top_k_communities,
            threshold=self.tau_c
        )
        
        # Step 2: Get chunks from relevant communities
        retrieved_chunks = []
        seen_chunk_ids = set()
        
        for community_data in relevant_communities:
            # Handle tuple format (community, score)
            if isinstance(community_data, tuple):
                community, score = community_data
            else:
                community = community_data
                score = 1.0
            
            # Make sure community is a dictionary
            if not isinstance(community, dict):
                continue
            
            chunk_ids = community.get("chunks", [])
            community_id = community.get("id", "unknown")
            
            for chunk_id in chunk_ids:
                if chunk_id in seen_chunk_ids or chunk_id not in self.chunk_dict:
                    continue
                
                chunk = self.chunk_dict[chunk_id]
                
                # Compute chunk relevance to query
                chunk_text = chunk.get("text", "")
                if not chunk_text:
                    continue
                    
                chunk_embedding = self.model.encode([chunk_text], convert_to_numpy=True)[0]
                
                chunk_relevance = cosine_similarity(
                    chunk_embedding.reshape(1, -1),
                    query_embedding.reshape(1, -1)
                )[0][0]
                
                retrieved_chunks.append({
                    "chunk": chunk,
                    "community_id": community_id,
                    "community_score": float(score),
                    "chunk_relevance": float(chunk_relevance)
                })
                seen_chunk_ids.add(chunk_id)
        
        # Sort by relevance and return top-k
        retrieved_chunks.sort(key=lambda x: x["chunk_relevance"], reverse=True)
        
        # Build communities list for response
        communities_list = []
        for community_data in relevant_communities:
            if isinstance(community_data, tuple):
                community, score = community_data
            else:
                community = community_data
                score = 1.0
            
            if isinstance(community, dict):
                communities_list.append({
                    "id": community.get("id", "unknown"),
                    "summary": community.get("summary", ""),
                    "score": float(score)
                })
        
        return {
            "query": query,
            "communities": communities_list,
            "chunks": retrieved_chunks[:top_k_chunks],
            "method": "global_graph_rag"
        }
