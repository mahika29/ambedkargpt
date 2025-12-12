import json
import pickle
from typing import Dict, Any, List
import networkx as nx
from collections import Counter


class GraphBuilder:
    def __init__(self):
        self.graph = nx.Graph()

    def build_graph(self, entities: Dict[str, Any], relationships: List[Dict[str, Any]]) -> nx.Graph:
        """
        Build a networkx graph from entities and relationships.
        
        Nodes = entities
        Edges = relationships
        """
        # Add nodes (entities)
        for entity_text, entity_data in entities.items():
            self.graph.add_node(
                entity_text,
                type=entity_data["type"],
                chunks=entity_data["chunks"],
                frequency=len(entity_data["chunks"]),
            )
        
        # Add edges (relationships)
        edge_counter = Counter()
        for rel in relationships:
            subj = rel["subject"]
            obj = rel["object"]
            relation = rel["relation"]
            
            # Only add edges if both entities exist as nodes
            if subj in self.graph.nodes and obj in self.graph.nodes:
                edge_counter[(subj, obj, relation)] += 1
        
        for (subj, obj, relation), count in edge_counter.items():
            self.graph.add_edge(
                subj,
                obj,
                relation=relation,
                weight=count,
            )
        
        return self.graph

    def get_graph_stats(self) -> Dict[str, int]:
        """Get basic graph statistics."""
        return {
            "nodes": self.graph.number_of_nodes(),
            "edges": self.graph.number_of_edges(),
            "connected_components": nx.number_connected_components(self.graph),
        }

    def save_graph(self, output_path: str) -> None:
        """Save the graph to a pickle file."""
        with open(output_path, "wb") as f:
            pickle.dump(self.graph, f)


if __name__ == "__main__":
    # Load entities and relationships
    with open("data/processed/entities_relationships.json", "r", encoding="utf-8") as f:
        data = json.load(f)
    
    builder = GraphBuilder()
    graph = builder.build_graph(data["entities"], data["relationships"])
    
    stats = builder.get_graph_stats()
    print(f"✅ Built knowledge graph:")
    print(f"   Nodes (entities): {stats['nodes']}")
    print(f"   Edges (relationships): {stats['edges']}")
    print(f"   Connected components: {stats['connected_components']}")
    
    builder.save_graph("data/processed/knowledge_graph.pkl")
