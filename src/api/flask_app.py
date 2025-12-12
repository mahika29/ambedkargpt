"""
Flask REST API for AmbedkarGPT.
Provides endpoints for Q&A, explainability, graph visualization, and comparisons.
"""

from flask import Flask, request, jsonify
from flask_cors import CORS
import json
import pickle
import traceback
from pathlib import Path

# Import your existing modules
import sys
sys.path.append(str(Path(__file__).parent.parent.parent))

from src.retrieval.local_search import LocalGraphSearch
from src.retrieval.global_search import GlobalGraphSearch
from src.llm.llm_client import OllamaClient
from src.llm.answer_generator import AnswerGenerator

app = Flask(__name__)
CORS(app)  # Enable CORS for frontend

# ============================================================================
# GLOBAL STATE - Load once at startup
# ============================================================================

print("🚀 Loading AmbedkarGPT backend...")

# Load data
with open("data/processed/knowledge_graph.pkl", "rb") as f:
    graph = pickle.load(f)

with open("data/processed/chunks.json", "r", encoding="utf-8") as f:
    chunks = json.load(f)

with open("data/processed/entities_relationships.json", "r", encoding="utf-8") as f:
    data = json.load(f)
    entities_data = data["entities"]
    relationships_data = data["relationships"]

with open("data/processed/community_summaries.json", "r", encoding="utf-8") as f:
    community_summaries = json.load(f)

with open("data/processed/communities.pkl", "rb") as f:
    communities = pickle.load(f)

# Initialize searchers
local_searcher = LocalGraphSearch(graph, chunks, entities_data, tau_e=0.3, tau_d=0.3)
global_searcher = GlobalGraphSearch(community_summaries, chunks, entities_data)

# Initialize LLM
llm_client = OllamaClient(model="mistral:latest", temperature=0.1)

if not llm_client.is_available():
    print("⚠️  WARNING: Ollama is not running. LLM generation will fail.")
    print("   Please start Ollama: 'ollama serve'")
else:
    print("✅ Ollama connected")

# Initialize answer generator
answer_gen = AnswerGenerator(llm_client, local_searcher, global_searcher)

print("✅ Backend ready!\n")

# ============================================================================
# API ENDPOINTS
# ============================================================================

@app.route('/api/health', methods=['GET'])
def health_check():
    """Health check endpoint."""
    return jsonify({
        "status": "ok",
        "message": "AmbedkarGPT API is running",
        "ollama_available": llm_client.is_available(),
        "stats": {
            "chunks": len(chunks),
            "entities": len(entities_data),
            "communities": len(communities),
            "relationships": len(relationships_data)
        }
    })

@app.route('/api/ask', methods=['POST'])
def ask_question():
    """
    Main Q&A endpoint.
    
    Request body:
    {
        "question": "What did Ambedkar say about caste?",
        "method": "combined",  // "local", "global", or "combined"
        "history": null  // optional conversation history
    }
    """
    try:
        data = request.get_json()
        
        if not data or 'question' not in data:
            return jsonify({"error": "Missing 'question' field"}), 400
        
        question = data['question']
        method = data.get('method', 'combined')
        history = data.get('history', None)
        
        # Generate answer
        result = answer_gen.ask(question, method=method, history=history)
        
        return jsonify({
            "success": True,
            "question": question,
            "answer": result.get("answer"),
            "method": method,
            "metadata": {
                "entities": result.get("local_entities", result.get("entities", [])),
                "communities": result.get("global_communities", result.get("communities", [])),
            }
        })
        
    except Exception as e:
        print(f"Error in /api/ask: {e}")
        traceback.print_exc()
        return jsonify({
            "success": False,
            "error": str(e)
        }), 500

@app.route('/api/explain', methods=['POST'])
def explain_retrieval():
    """
    Explainability endpoint - shows WHY the system retrieved certain chunks.
    
    Request body:
    {
        "question": "What did Ambedkar say about caste?",
        "method": "combined"
    }
    """
    try:
        data = request.get_json()
        question = data.get('question')
        method = data.get('method', 'combined')
        
        if not question:
            return jsonify({"error": "Missing 'question' field"}), 400
        
        # Get retrieval results without LLM generation
        if method in ['local', 'combined']:
            local_results = local_searcher.search(question, top_k=5)
        else:
            local_results = None
        
        if method in ['global', 'combined']:
            global_results = global_searcher.search(question, top_k_communities=3, top_k_chunks=5)
        else:
            global_results = None
        
        # Build explanation
        explanation = {
            "question": question,
            "method": method,
            "steps": []
        }
        
        if local_results:
            explanation["steps"].append({
                "step": "Local Search (Entity-based)",
                "description": "Found relevant entities in knowledge graph",
                "entities": [
                    {
                        "name": e["name"],
                        "score": round(e["score"], 3),
                        "relevance": "High" if e["score"] > 0.7 else "Medium" if e["score"] > 0.5 else "Low"
                    }
                    for e in local_results["entities"][:3]
                ],
                "chunks_found": len(local_results["chunks"])
            })
        
        if global_results:
            explanation["steps"].append({
                "step": "Global Search (Community-based)",
                "description": "Found relevant themes in document",
                "communities": [
                    {
                        "id": c["id"],
                        "score": round(c["score"], 3),
                        "summary": c["summary"][:150] + "..."
                    }
                    for c in global_results["communities"]
                ],
                "chunks_found": len(global_results["chunks"])
            })
        
        return jsonify({
            "success": True,
            "explanation": explanation
        })
        
    except Exception as e:
        print(f"Error in /api/explain: {e}")
        traceback.print_exc()
        return jsonify({"success": False, "error": str(e)}), 500

@app.route('/api/graph/query', methods=['POST'])
def get_filtered_graph():
    """
    Get filtered graph data based on query.
    
    Request body:
    {
        "query": "caste system",  // optional: filter by relevance to query
        "max_nodes": 50  // optional: limit nodes
    }
    """
    try:
        data = request.get_json() or {}
        query = data.get('query', None)
        max_nodes = data.get('max_nodes', 50)
        
        # If query provided, get relevant entities
        if query:
            local_results = local_searcher.search(query, top_k=10)
            relevant_entity_names = [e["name"] for e in local_results["entities"]]
            
            # Build subgraph
            nodes = []
            edges = []
            
            for entity_name in relevant_entity_names[:max_nodes]:
                if entity_name in entities_data:
                    entity = entities_data[entity_name]
                    nodes.append({
                        "id": entity_name,
                        "label": entity_name,
                        "type": entity.get("type", "UNKNOWN"),
                        "size": len(entity.get("chunks", [])) + 10
                    })
            
            # Add edges from relationships
            for rel in relationships_data:
                if rel["subject"] in relevant_entity_names and rel["object"] in relevant_entity_names:
                    edges.append({
                        "source": rel["subject"],
                        "target": rel["object"],
                        "label": rel["relation"]
                    })
        
        else:
            # Return top entities by chunk count
            top_entities = sorted(
                entities_data.items(),
                key=lambda x: len(x[1].get("chunks", [])),
                reverse=True
            )[:max_nodes]
            
            nodes = [
                {
                    "id": name,
                    "label": name,
                    "type": data.get("type", "UNKNOWN"),
                    "size": len(data.get("chunks", [])) + 10
                }
                for name, data in top_entities
            ]
            
            # Add edges
            edges = [
                {
                    "source": rel["subject"],
                    "target": rel["object"],
                    "label": rel["relation"]
                }
                for rel in relationships_data
                if rel["subject"] in [n["id"] for n in nodes] and 
                   rel["object"] in [n["id"] for n in nodes]
            ]
        
        return jsonify({
            "success": True,
            "nodes": nodes,
            "edges": edges,
            "stats": {
                "total_nodes": len(nodes),
                "total_edges": len(edges)
            }
        })
        
    except Exception as e:
        print(f"Error in /api/graph/query: {e}")
        traceback.print_exc()
        return jsonify({"success": False, "error": str(e)}), 500

@app.route('/api/graph', methods=['GET'])
def get_d3_graph_data():
    """
    Export knowledge graph for D3.js interactive visualization
    """
    try:
        import os
        
        graph_path = os.path.join('data', 'processed', 'knowledge_graph.pkl')
        
        if not os.path.exists(graph_path):
            return jsonify({
                'success': False,
                'error': 'Knowledge graph not found. Please run build_graph.py first.'
            }), 404
        
        # Load the graph (it's a direct NetworkX Graph object)
        with open(graph_path, 'rb') as f:
            graph_obj = pickle.load(f)
        
        # Verify it's a NetworkX graph
        if not hasattr(graph_obj, 'nodes') or not hasattr(graph_obj, 'edges'):
            return jsonify({
                'success': False,
                'error': f'Invalid graph type: {type(graph_obj).__name__}. Expected NetworkX graph.'
            }), 500
        
        print(f"🔍 Graph type: {type(graph_obj)}")
        print(f"📊 Total nodes: {graph_obj.number_of_nodes()}")
        print(f"🔗 Total edges: {graph_obj.number_of_edges()}")
        
        # Extract nodes and links for D3.js
        nodes = []
        links = []
        
        # Get nodes (entities) with community info
        for node_id, node_data in graph_obj.nodes(data=True):
            # Handle both string and object node IDs
            node_name = str(node_id)
            if isinstance(node_data, dict):
                node_name = node_data.get('name', str(node_id))
            
            nodes.append({
                'id': str(node_id),  # MUST be string for D3.js
                'name': node_name,
                'type': node_data.get('type', 'ENTITY') if isinstance(node_data, dict) else 'ENTITY',
                'community': node_data.get('community', 0) if isinstance(node_data, dict) else 0,
                'degree': graph_obj.degree(node_id)
            })
        
        # Get links (relationships)
        for source, target, edge_data in graph_obj.edges(data=True):
            links.append({
                'source': str(source),  # MUST be string for D3.js
                'target': str(target),
                'relation': edge_data.get('relation', 'related_to') if isinstance(edge_data, dict) else 'related_to'
            })
        
        print(f"✅ Extracted {len(nodes)} nodes and {len(links)} links")
        
        # Limit to top 100 nodes for performance
        if len(nodes) > 100:
            # Sort by degree (most connected first)
            nodes_sorted = sorted(nodes, key=lambda x: x['degree'], reverse=True)
            top_nodes = nodes_sorted[:100]
            top_node_ids = {n['id'] for n in top_nodes}
            
            # Filter links to only include top nodes
            links_filtered = [l for l in links if l['source'] in top_node_ids and l['target'] in top_node_ids]
            
            print(f"✂️  Trimmed to top 100 nodes with {len(links_filtered)} links")
            
            return jsonify({
                'success': True,
                'nodes': top_nodes,
                'links': links_filtered,
                'total_nodes': len(nodes),
                'total_links': len(links),
                'note': 'Showing top 100 most connected nodes for performance'
            })
        
        return jsonify({
            'success': True,
            'nodes': nodes,
            'links': links,
            'total_nodes': len(nodes),
            'total_links': len(links)
        })
        
    except Exception as e:
        import traceback as tb
        print("❌ ERROR in graph loading:")
        tb.print_exc()
        return jsonify({
            'success': False,
            'error': f'Graph loading error: {str(e)}'
        }), 500


@app.route('/api/compare', methods=['POST'])
def compare_queries():
    """
    Compare two queries side-by-side.
    
    Request body:
    {
        "query1": "What did Ambedkar say about caste?",
        "query2": "What did Ambedkar say about Buddhism?"
    }
    """
    try:
        data = request.get_json()
        query1 = data.get('query1')
        query2 = data.get('query2')
        
        if not query1 or not query2:
            return jsonify({"error": "Missing query1 or query2"}), 400
        
        # Get answers for both
        result1 = answer_gen.ask(query1, method='combined')
        result2 = answer_gen.ask(query2, method='combined')
        
        # Find common entities/themes
        entities1 = set(e["name"] for e in result1.get("local_entities", [])[:5])
        entities2 = set(e["name"] for e in result2.get("local_entities", [])[:5])
        common_entities = list(entities1 & entities2)
        
        return jsonify({
            "success": True,
            "comparison": {
                "query1": {
                    "question": query1,
                    "answer": result1["answer"],
                    "key_entities": list(entities1)[:5]
                },
                "query2": {
                    "question": query2,
                    "answer": result2["answer"],
                    "key_entities": list(entities2)[:5]
                },
                "common_themes": common_entities
            }
        })
        
    except Exception as e:
        print(f"Error in /api/compare: {e}")
        traceback.print_exc()
        return jsonify({"success": False, "error": str(e)}), 500

@app.route('/api/demo', methods=['GET'])
def run_demo():
    """
    Run preset demo questions.
    Returns results for 5 predefined questions.
    """
    try:
        demo_questions = [
            "What did Dr. Ambedkar say about the caste system?",
            "What were Dr. Ambedkar's views on social reform?",
            "How did Dr. Ambedkar critique Hindu social structures?",
            "What role did education play in Ambedkar's philosophy?",
            "What did Ambedkar say about untouchability?"
        ]
        
        results = []
        for question in demo_questions:
            result = answer_gen.ask(question, method='combined')
            results.append({
                "question": question,
                "answer": result["answer"],
                "method": "combined"
            })
        
        return jsonify({
            "success": True,
            "demo_results": results
        })
        
    except Exception as e:
        print(f"Error in /api/demo: {e}")
        traceback.print_exc()
        return jsonify({"success": False, "error": str(e)}), 500

# ============================================================================
# RUN SERVER
# ============================================================================

if __name__ == '__main__':
    print("=" * 70)
    print("🚀 AmbedkarGPT Flask API Server")
    print("=" * 70)
    print("\n📡 API Endpoints:")
    print("   GET  /api/health           - Health check")
    print("   POST /api/ask              - Ask questions")
    print("   POST /api/explain          - Get retrieval explanation")
    print("   GET  /api/graph            - Get D3.js graph data")
    print("   POST /api/graph/query      - Get filtered graph data")
    print("   POST /api/compare          - Compare two queries")
    print("   GET  /api/demo             - Run demo questions")
    print("\n🌐 Server starting at http://localhost:5000")
    print("=" * 70)
    print()
    
    app.run(host='0.0.0.0', port=5000, debug=True)
