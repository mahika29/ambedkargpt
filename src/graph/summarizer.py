import json
import pickle
from typing import Dict, List, Any
import networkx as nx
import requests


class CommunitySummarizer:
    def __init__(self, graph: nx.Graph, communities: Dict[int, List[str]], 
                 ollama_url: str = "http://localhost:11434/api/generate",
                 model: str = "llama3:8b"):
        self.graph = graph
        self.communities = communities
        self.ollama_url = ollama_url
        self.model = model
        self.summaries = {}

    def call_ollama(self, prompt: str) -> str:
        """Call local Ollama API to generate text."""
        try:
            response = requests.post(
                self.ollama_url,
                json={
                    "model": self.model,
                    "prompt": prompt,
                    "stream": False,
                },
                timeout=60,
            )
            if response.status_code == 200:
                return response.json()["response"]
            else:
                return f"Error: {response.status_code}"
        except Exception as e:
            return f"Error calling Ollama: {str(e)}"

    def generate_community_summary(self, community_id: int, max_entities: int = 20) -> str:
        """
        Generate a summary for a community using LLM.
        
        Implements Equation 3 from SemRAG paper:
        S(Ci) = LLMsummarize(∪_{v∈Vi} s(v) ∪ ∪_{(vj,vk)∈Ei} s(vj, vk))
        """
        nodes = self.communities[community_id]
        
        # Limit to most frequent entities to avoid token overflow
        if len(nodes) > max_entities:
            # Sort by frequency (number of chunks they appear in)
            node_freq = [(n, self.graph.nodes[n].get('frequency', 1)) for n in nodes]
            node_freq.sort(key=lambda x: x[1], reverse=True)
            nodes = [n for n, _ in node_freq[:max_entities]]
        
        # Collect entity information (nodes)
        entity_info = []
        for node in nodes:
            node_data = self.graph.nodes[node]
            entity_type = node_data.get('type', 'UNKNOWN')
            entity_info.append(f"- {node} ({entity_type})")
        
        # Collect relationship information (edges)
        subgraph = self.graph.subgraph(nodes)
        relationship_info = []
        for u, v, data in subgraph.edges(data=True):
            relation = data.get('relation', 'related_to')
            relationship_info.append(f"- {u} {relation} {v}")
        
        # Build prompt for LLM
        prompt = f"""Summarize this knowledge community from Dr. B.R. Ambedkar's works in 2-3 sentences. Focus on the main theme and key connections.

Entities in this community:
{chr(10).join(entity_info[:15])}

Relationships:
{chr(10).join(relationship_info[:10]) if relationship_info else "No explicit relationships"}

Summary:"""
        
        summary = self.call_ollama(prompt)
        return summary.strip()

    def summarize_all_communities(self, top_k: int = 50) -> Dict[int, str]:
        """
        Generate summaries for top-K largest communities.
        """
        # Sort communities by size
        sorted_communities = sorted(
            self.communities.items(),
            key=lambda x: len(x[1]),
            reverse=True
        )
        
        print(f"Generating summaries for top {top_k} communities...")
        
        for i, (comm_id, nodes) in enumerate(sorted_communities[:top_k]):
            print(f"  [{i+1}/{top_k}] Community {comm_id} ({len(nodes)} entities)...")
            summary = self.generate_community_summary(comm_id)
            self.summaries[comm_id] = {
                "size": len(nodes),
                "entities": nodes,
                "summary": summary,
            }
        
        return self.summaries

    def save_summaries(self, output_path: str) -> None:
        """Save community summaries to JSON."""
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(self.summaries, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    # Load graph and communities
    with open("data/processed/knowledge_graph.pkl", "rb") as f:
        graph = pickle.load(f)
    
    with open("data/processed/communities.pkl", "rb") as f:
        communities = pickle.load(f)
    
    # Check if Ollama is running
    print("🔍 Checking Ollama connection...")
    try:
        response = requests.get("http://localhost:11434/api/tags", timeout=5)
        if response.status_code == 200:
            print("✅ Ollama is running")
        else:
            print("⚠️  Ollama connection issue")
    except Exception as e:
        print(f"❌ Ollama not reachable: {e}")
        print("Please start Ollama first: run 'ollama serve' in another terminal")
        exit(1)
    
    summarizer = CommunitySummarizer(graph, communities, model="mistral:latest")

    
    # Generate summaries for top 50 communities (adjust if too slow)
    summaries = summarizer.summarize_all_communities(top_k=50)
    
    print(f"\n✅ Generated {len(summaries)} community summaries")
    
    # Save
    summarizer.save_summaries("data/processed/community_summaries.json")
    
    # Show sample
    print("\n📝 Sample summary:")
    first_comm_id = list(summaries.keys())[0]
    print(f"Community {first_comm_id}:")
    print(summaries[first_comm_id]["summary"])
