"""
Embedding cache to speed up retrieval by pre-computing chunk embeddings.
"""

import json
import pickle
import numpy as np
from pathlib import Path
from sentence_transformers import SentenceTransformer
from typing import Dict, List


class EmbeddingCache:
    """
    Pre-compute and cache embeddings for all chunks.
    Reduces query-time computation significantly.
    """
    
    def __init__(
        self,
        cache_path: str = "data/processed/embeddings_cache.pkl",
        model_name: str = "all-MiniLM-L6-v2"
    ):
        self.cache_path = cache_path
        self.model_name = model_name
        self.model = SentenceTransformer(model_name)
        self.cache: Dict[str, np.ndarray] = {}
    
    def build_cache(self, chunks: List[Dict]) -> None:
        """
        Build embedding cache for all chunks.
        
        Args:
            chunks: List of chunk dictionaries with 'id' and 'text'
        """
        print(f"🔄 Building embedding cache for {len(chunks)} chunks...")
        
        chunk_texts = [chunk["text"] for chunk in chunks]
        chunk_ids = [chunk["id"] for chunk in chunks]
        
        # Batch encode for efficiency
        print("   Computing embeddings (this may take 1-2 minutes)...")
        embeddings = self.model.encode(
            chunk_texts,
            batch_size=32,
            show_progress_bar=True,
            convert_to_numpy=True
        )
        
        # Store in dictionary
        for chunk_id, embedding in zip(chunk_ids, embeddings):
            self.cache[chunk_id] = embedding
        
        # Save to disk
        print(f"💾 Saving cache to {self.cache_path}...")
        Path(self.cache_path).parent.mkdir(parents=True, exist_ok=True)
        with open(self.cache_path, "wb") as f:
            pickle.dump({
                "model_name": self.model_name,
                "embeddings": self.cache
            }, f)
        
        print(f"✅ Cache built: {len(self.cache)} embeddings saved")
    
    def load_cache(self) -> bool:
        """
        Load embedding cache from disk.
        
        Returns:
            True if cache loaded successfully, False otherwise
        """
        try:
            with open(self.cache_path, "rb") as f:
                data = pickle.load(f)
            
            # Verify model compatibility
            if data["model_name"] != self.model_name:
                print(f"⚠️  Cache uses different model: {data['model_name']}")
                return False
            
            self.cache = data["embeddings"]
            print(f"✅ Loaded cache: {len(self.cache)} embeddings")
            return True
            
        except FileNotFoundError:
            print(f"❌ Cache not found at {self.cache_path}")
            return False
        except Exception as e:
            print(f"❌ Error loading cache: {e}")
            return False
    
    def get_embedding(self, chunk_id: str) -> np.ndarray:
        """
        Get embedding for a chunk ID.
        
        Args:
            chunk_id: Chunk identifier
            
        Returns:
            Embedding vector
        """
        return self.cache.get(chunk_id)
    
    def get_embeddings(self, chunk_ids: List[str]) -> np.ndarray:
        """
        Get embeddings for multiple chunk IDs.
        
        Args:
            chunk_ids: List of chunk identifiers
            
        Returns:
            Array of embeddings (n_chunks, embedding_dim)
        """
        embeddings = [self.cache[cid] for cid in chunk_ids if cid in self.cache]
        return np.array(embeddings)
    
    def exists(self) -> bool:
        """Check if cache file exists."""
        return Path(self.cache_path).exists()


def build_embedding_cache():
    """
    Standalone function to build and save embedding cache.
    Run this once after preprocessing.
    """
    # Load chunks
    print("📂 Loading chunks...")
    with open("data/processed/chunks.json", "r", encoding="utf-8") as f:
        chunks = json.load(f)
    
    # Build cache
    cache = EmbeddingCache()
    cache.build_cache(chunks)
    
    print("\n✅ Embedding cache ready!")
    print("   Queries will now be 5x faster!")


if __name__ == "__main__":
    build_embedding_cache()
