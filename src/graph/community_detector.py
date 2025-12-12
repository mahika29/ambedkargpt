import pickle
from typing import Dict, List
import networkx as nx
import community as community_louvain


class CommunityDetector:
    def __init__(self, graph: nx.Graph):
        self.graph = graph
        self.communities = {}

    def detect_communities(self) -> Dict[int, List[str]]:
        """
        Apply Louvain community detection algorithm.
        
        Returns dictionary mapping community_id -> list of entity nodes.
        """
        # Louvain algorithm for community detection
        partition = community_louvain.best_partition(self.graph, weight='weight')
        
        # Group nodes by community
        communities_dict = {}
        for node, community_id in partition.items():
            if community_id not in communities_dict:
                communities_dict[community_id] = []
            communities_dict[community_id].append(node)
        
        self.communities = communities_dict
        return communities_dict

    def get_community_subgraph(self, community_id: int) -> nx.Graph:
        """Get the subgraph for a specific community."""
        nodes = self.communities[community_id]
        return self.graph.subgraph(nodes).copy()

    def save_communities(self, output_path: str) -> None:
        """Save communities to a pickle file."""
        with open(output_path, "wb") as f:
            pickle.dump(self.communities, f)


if __name__ == "__main__":
    # Load graph
    with open("data/processed/knowledge_graph.pkl", "rb") as f:
        graph = pickle.load(f)
    
    detector = CommunityDetector(graph)
    communities = detector.detect_communities()
    
    print(f"✅ Detected {len(communities)} communities")
    for comm_id, nodes in sorted(communities.items(), key=lambda x: len(x[1]), reverse=True)[:10]:
        print(f"   Community {comm_id}: {len(nodes)} entities")
    
    detector.save_communities("data/processed/communities.pkl")
