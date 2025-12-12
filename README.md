# 🎓 AmbedkarGPT - Knowledge Graph RAG System

AI-powered question-answering system for exploring Dr. B.R. Ambedkar's works using **SemRAG** (Semantic Knowledge Graph Retrieval-Augmented Generation).

[![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Framework: Flask](https://img.shields.io/badge/framework-Flask-green.svg)](https://flask.palletsprojects.com/)

---

## 📋 Table of Contents

- [Overview](#overview)
- [Features](#features)
- [Architecture](#architecture)
- [Tech Stack](#tech-stack)
- [Installation](#installation)
- [Usage](#usage)
- [Project Structure](#project-structure)
- [Implementation Details](#implementation-details)
- [Demo](#demo)
- [Future Enhancements](#future-enhancements)

---

## 🌟 Overview

This project implements a **Retrieval-Augmented Generation (RAG)** system based on the **SemRAG research paper**, designed to answer questions about Dr. B.R. Ambedkar's philosophical and political works. 

Unlike traditional RAG systems that rely solely on vector similarity, **AmbedkarGPT** builds a **knowledge graph** from text, enabling:
- **Entity-based retrieval** (Local Search)
- **Community-based retrieval** (Global Search)
- **Semantic understanding** through graph relationships

**Dataset:** 94-page PDF of Dr. B.R. Ambedkar's writings on caste, Buddhism, democracy, and social reform.

---

## ✨ Features

### Core Capabilities
- ✅ **Semantic Chunking** - Intelligent text segmentation using cosine similarity (Algorithm 1)
- ✅ **Knowledge Graph Construction** - 923 entities, relationships, and 864 thematic communities
- ✅ **Dual Retrieval Modes:**
  - **Local Search** (Equation 4) - Entity-focused retrieval
  - **Global Search** (Equation 5) - Community-based retrieval
  - **Combined Mode** - Hybrid approach for comprehensive answers
- ✅ **LLM Integration** - Mistral 7B via Ollama for answer generation
- ✅ **Interactive Web UI** - Clean, responsive interface with dark mode

### Advanced Features
- 🔍 **Real-time Statistics** - Track entities, communities, and chunks
- 📊 **Knowledge Graph Visualization** - Interactive D3.js network diagram
- 💬 **Chat History** - Contextual conversation tracking
- 🎨 **Explainability** - Transparent retrieval process
- ⚡ **Fast Retrieval** - Optimized similarity search with caching

---

## 🏗️ Architecture

┌─────────────────────────────────────────────────────────────┐
│ User Query │
└───────────────────────┬─────────────────────────────────────┘
│
▼
┌──────────────────────────────┐
│ Query Embedding (MiniLM) │
└──────────────┬───────────────┘
│
┌─────────────┴─────────────┐
│ │
▼ ▼
┌─────────────────┐ ┌─────────────────┐
│ Local Search │ │ Global Search │
│ (Entities) │ │ (Communities) │
└────────┬────────┘ └────────┬────────┘
│ │
└────────────┬──────────────┘
▼
┌────────────────────────┐
│ Context Aggregation │
└───────────┬────────────┘
▼
┌────────────────────────┐
│ Mistral 7B LLM │
│ (Answer Generation) │
└───────────┬────────────┘
▼
┌────────────────────────┐
│ Final Answer + Cite │
└────────────────────────┘



---

## 🛠️ Tech Stack

### Core Technologies
| Component | Technology | Purpose |
|-----------|------------|---------|
| **Language** | Python 3.12 | Primary development language |
| **NLP** | spaCy (`en_core_web_sm`) | Entity extraction, dependency parsing |
| **Embeddings** | `sentence-transformers` (`all-MiniLM-L6-v2`) | Text embeddings for similarity |
| **Graph** | NetworkX | Knowledge graph structure |
| **Community Detection** | Leiden Algorithm (`leidenalg`) | Thematic clustering |
| **LLM** | Ollama (Mistral 7B) | Answer generation |
| **Backend** | Flask | REST API server |
| **Frontend** | HTML/CSS/JS + D3.js | Interactive UI and visualization |

### Key Libraries
sentence-transformers==2.2.2
spacy==3.7.2
networkx==3.2.1
leidenalg==0.10.2
igraph==0.11.3
flask==3.0.0
flask-cors==4.0.0
ollama==0.1.6
pypdf==3.17.4
numpy==1.26.2
scikit-learn==1.3.2



---

## 📦 Installation

### Prerequisites
- Python 3.9 or higher
- [Ollama](https://ollama.ai/) installed and running
- 8GB+ RAM recommended

### Step-by-Step Setup

1. Clone the repository
git clone https://github.com/mahika29/ambedkargpt.git
cd ambedkargpt

2. Create virtual environment
python -m venv venv
source venv/bin/activate # On Windows: venv\Scripts\activate

3. Install dependencies
pip install -r requirements.txt

4. Download spaCy language model
python -m spacy download en_core_web_sm

5. Install and start Ollama
Download from: https://ollama.ai/download
ollama pull mistral:latest

6. Build the knowledge graph (takes 5-10 minutes)
python src/pipeline/build_graph.py

7. Start the Flask server
python src/api/flask_app.py


### Verify Installation

Check Ollama is running
ollama list

Should see: mistral:latest
Test the API
curl http://localhost:5000/api/health



---

## 🚀 Usage

### Starting the System

1. Start Ollama (if not running)
ollama serve

2. Start Flask API
python src/api/flask_app.py

3. Open browser
Navigate to: http://localhost:5000


### Using the Web Interface

1. **Chat Tab** 💬
   - Type your question about Ambedkar's works
   - Select search method (Local/Global/Combined)
   - Get AI-generated answers with context

2. **Stats Tab** 📊
   - View system metrics
   - Total entities: 923
   - Total communities: 864
   - Total chunks: 321

3. **Graph Tab** 🕸️
   - Visualize knowledge graph
   - Click nodes to see entity details
   - Explore relationships interactively

### Example Questions

"What did Ambedkar say about the caste system?"

"How did Ambedkar view Buddhism?"

"What was Ambedkar's critique of Hinduism?"

"What were Ambedkar's ideas on democracy?"

"How did Ambedkar address untouchability?"



### API Endpoints

Health check
GET /api/health

Ask a question
POST /api/ask
{
"question": "What did Ambedkar say about caste?",
"method": "combined"
}

Get graph data
GET /api/graph

Get node details
GET /api/graph/node/<node_id>

Get retrieval explanation
POST /api/explain
{
"question": "Your question here",
"method": "combined"
}



---

## 📁 Project Structure

ambedkargpt/
│
├── data/
│ ├── Ambedkar_book.pdf # Source document (94 pages)
│ └── processed/
│ ├── chunks.json # 321 semantic chunks
│ ├── entities_relationships.json # Extracted entities & relations
│ ├── community_summaries.json # LLM-generated summaries
│ ├── knowledge_graph.pkl # NetworkX graph (generated)
│ └── communities.pkl # Leiden communities (generated)
│
├── src/
│ ├── chunking/
│ │ ├── semantic_chunker.py # Algorithm 1: Semantic chunking
│ │ └── buffer_merger.py # Chunk merging logic
│ │
│ ├── graph/
│ │ ├── entity_extractor.py # spaCy NER extraction
│ │ ├── graph_builder.py # NetworkX graph construction
│ │ ├── community_detector.py # Leiden algorithm
│ │ └── summarizer.py # LLM-based summaries
│ │
│ ├── retrieval/
│ │ ├── local_search.py # Equation 4: Entity-based retrieval
│ │ ├── global_search.py # Equation 5: Community-based retrieval
│ │ ├── ranker.py # Result ranking
│ │ └── embedding_cache.py # Embedding caching
│ │
│ ├── llm/
│ │ ├── llm_client.py # Ollama client wrapper
│ │ ├── prompt_templates.py # Prompt engineering
│ │ └── answer_generator.py # Answer synthesis
│ │
│ ├── api/
│ │ └── flask_app.py # REST API server
│ │
│ └── pipeline/
│ └── build_graph.py # End-to-end pipeline
│
├── frontend/
│ └── index.html # Web UI (vanilla JS + Tailwind)
│
├── tests/
│ ├── test_chunking.py
│ ├── test_retrieval.py
│ └── test_integration.py
│
├── .gitignore
├── requirements.txt
├── config.yaml # Hyperparameters
├── APPROACH.md # Technical documentation
└── README.md # This file



---

## 🔬 Implementation Details

### 1. Semantic Chunking (Algorithm 1)

Breaks document into semantically coherent chunks
Uses sentence embeddings + cosine similarity
Max chunk size: 1024 tokens
Buffer merging: 3 sentences overlap
text

**Output:** 321 chunks from 94-page PDF

### 2. Knowledge Graph Construction

Entity Extraction: spaCy NER
Relationship Extraction: Dependency parsing
Graph: 923 nodes, 1200+ edges
Community Detection: Leiden algorithm (864 communities)


**Key Entities:** Ambedkar, Caste, Hinduism, Buddhism, Democracy, Untouchability, Constitution

### 3. Local Search (Equation 4)

D_retrieved = Top-k[(v ∈ V, g ∈ G) |
sim(v, Q+H) ≥ τ_e ∧
sim(g, v) ≥ τ_d]
Steps:
1. Find entities similar to query (τ_e = 0.3)
2. Get chunks containing those entities (τ_d = 0.3)
3. Rank by combined similarity


**Best for:** Specific questions about entities (e.g., "What did Ambedkar say about X?")

### 4. Global Search (Equation 5)

D_retrieved = Top-k[r ∈ R_Top-K(Q) |
{c_i ∈ C_r, p_j ∈ c_i |
score(p_j, Q)}]
Steps:
1. Find relevant communities (τ_c = 0.3)
2. Extract chunks from those communities
3. Rank by community relevance × chunk relevance
text

**Best for:** Broad questions about themes (e.g., "What were Ambedkar's main ideas?")

### 5. LLM Prompt Engineering

Template:
"""
You are an expert on Dr. B.R. Ambedkar's works.
Context from knowledge graph:
{retrieved_chunks}
Key entities: {entities}
Related themes: {communities}
Question: {user_question}
Provide a comprehensive answer based on the context.
"""


---

## 🎬 Demo

### Sample Interaction

**User:** "What did Ambedkar say about the caste system?"

**System Processing:**
1. ✅ Embeds query using MiniLM
2. ✅ Local Search finds: `Caste`, `Untouchability`, `Hindu social order`
3. ✅ Global Search finds: `Social Reform` community
4. ✅ Retrieves 8 relevant chunks
5. ✅ Mistral generates answer

**Answer:**
> Dr. Ambedkar viewed the caste system as a fundamental obstacle to social equality in India. He argued that caste is not merely a division of labor but a hierarchical system that denies basic human rights to those deemed "untouchable." In his work "Annihilation of Caste," he advocated for the complete abolition of the caste system, stating that reform was insufficient and that the entire structure needed to be dismantled...

---

## 🔮 Future Enhancements

- [ ] Multi-document support (add more Ambedkar texts)
- [ ] Citation tracking (link answers to specific pages)
- [ ] Advanced graph queries (SPARQL-like interface)
- [ ] Conversational context (multi-turn dialogue)
- [ ] Export Q&A history (PDF/JSON)
- [ ] Multilingual support (Hindi, Marathi translations)
- [ ] Fine-tuned embedding model on Ambedkar corpus
- [ ] Graph neural networks for better retrieval

---

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

---

## 🙏 Acknowledgments

- **SemRAG Research Paper** - Original architecture and algorithms
- **Dr. B.R. Ambedkar** - Source material
- **Ollama Team** - Local LLM infrastructure
- **spaCy** - NLP processing
- **NetworkX** - Graph algorithms

---

## 👤 Author

**Mahika**
- GitHub: [@mahika29](https://github.com/mahika29)
- Built for: Kalpit Pvt Ltd - AI Engineering Intern Technical Round

---

## 📞 Contact

For questions or feedback about this project, please reach out via:
- GitHub Issues: [Create an issue](https://github.com/mahika29/ambedkargpt/issues)
- Email: [Your email]

---

**⭐ If you found this project interesting, please star the repository!**
