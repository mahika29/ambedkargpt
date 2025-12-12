"""
Basic tests to verify core functionality.
"""

import json
import pickle
import os


def test_data_files_exist():
    """Check that all processed data files were created."""
    required_files = [
        "data/processed/chunks.json",
        "data/processed/entities_relationships.json",
        "data/processed/knowledge_graph.pkl",
        "data/processed/communities.pkl",
        "data/processed/community_summaries.json",
    ]
    
    for filepath in required_files:
        assert os.path.exists(filepath), f"Missing file: {filepath}"
    
    print("✅ All data files exist")


def test_chunks_structure():
    """Verify chunks have correct structure."""
    with open("data/processed/chunks.json", "r", encoding="utf-8") as f:
        chunks = json.load(f)
    
    assert len(chunks) > 0, "No chunks found"
    assert isinstance(chunks, list), "Chunks should be a list"
    
    # Check first chunk structure
    chunk = chunks[0]
    assert "id" in chunk, "Chunk missing 'id' field"
    assert "text" in chunk, "Chunk missing 'text' field"
    assert isinstance(chunk["text"], str), "Chunk text should be string"
    assert len(chunk["text"]) > 0, "Chunk text is empty"
    
    print(f"✅ Chunks valid: {len(chunks)} chunks found")


def test_entities_structure():
    """Verify entities have correct structure."""
    with open("data/processed/entities_relationships.json", "r", encoding="utf-8") as f:
        data = json.load(f)
    
    assert "entities" in data, "Missing 'entities' key"
    assert "relationships" in data, "Missing 'relationships' key"
    
    entities = data["entities"]
    assert len(entities) > 0, "No entities found"
    
    # Check entity structure
    first_entity_name = list(entities.keys())[0]
    entity = entities[first_entity_name]
    assert "type" in entity, "Entity missing 'type' field"
    assert "chunks" in entity, "Entity missing 'chunks' field"
    
    print(f"✅ Entities valid: {len(entities)} entities, {len(data['relationships'])} relationships")


def test_knowledge_graph_structure():
    """Verify knowledge graph can be loaded."""
    with open("data/processed/knowledge_graph.pkl", "rb") as f:
        graph = pickle.load(f)
    
    assert graph.number_of_nodes() > 0, "Graph has no nodes"
    
    print(f"✅ Knowledge graph valid: {graph.number_of_nodes()} nodes, {graph.number_of_edges()} edges")


def test_communities_structure():
    """Verify communities structure."""
    with open("data/processed/communities.pkl", "rb") as f:
        communities = pickle.load(f)
    
    assert isinstance(communities, dict), "Communities should be a dictionary"
    assert len(communities) > 0, "No communities found"
    
    # Check first community
    first_comm_id = list(communities.keys())[0]
    first_comm = communities[first_comm_id]
    assert isinstance(first_comm, list), "Community should be a list of entities"
    
    print(f"✅ Communities valid: {len(communities)} communities")


def test_community_summaries_structure():
    """Verify community summaries structure."""
    with open("data/processed/community_summaries.json", "r", encoding="utf-8") as f:
        summaries = json.load(f)
    
    assert isinstance(summaries, dict), "Summaries should be a dictionary"
    assert len(summaries) > 0, "No summaries found"
    
    # Check first summary
    first_comm_id = list(summaries.keys())[0]
    summary = summaries[first_comm_id]
    assert "summary" in summary, "Summary missing 'summary' field"
    assert "entities" in summary, "Summary missing 'entities' field"
    assert "size" in summary, "Summary missing 'size' field"
    
    print(f"✅ Community summaries valid: {len(summaries)} summaries")


def test_token_limits():
    """Verify chunks respect token limits (rough check)."""
    with open("data/processed/chunks.json", "r", encoding="utf-8") as f:
        chunks = json.load(f)
    
    max_tokens_found = 0
    oversized_chunks = 0
    
    for chunk in chunks:
        # Rough token count (words)
        token_count = len(chunk["text"].split())
        if token_count > max_tokens_found:
            max_tokens_found = token_count
        if token_count > 1024:
            oversized_chunks += 1
    
    # Allow some tolerance (word count != exact tokens)
    assert oversized_chunks < len(chunks) * 0.1, f"Too many oversized chunks: {oversized_chunks}/{len(chunks)}"
    
    print(f"✅ Token limits OK: max {max_tokens_found} tokens, {oversized_chunks} oversized")


if __name__ == "__main__":
    print("Running basic tests...\n")
    
    test_data_files_exist()
    test_chunks_structure()
    test_entities_structure()
    test_knowledge_graph_structure()
    test_communities_structure()
    test_community_summaries_structure()
    test_token_limits()
    
    print("\n🎉 All tests passed!")
