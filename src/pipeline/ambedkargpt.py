import json
import pickle
import yaml
from pathlib import Path
from typing import Optional

from sentence_transformers import SentenceTransformer

from ..retrieval.local_search import LocalGraphSearch
from ..retrieval.global_search import GlobalGraphSearch
from ..llm.llm_client import OllamaClient
from ..llm.answer_generator import AnswerGenerator


class AmbedkarGPT:
    """
    Complete SemRAG pipeline for answering questions about Dr. B.R. Ambedkar's works.
    
    Implements the full architecture from the SemRAG paper:
    - Semantic chunking
    - Knowledge graph with communities
    - Local & global graph RAG search
    - LLM-based answer generation
    """
    
    def __init__(self, config_path: str = "config.yaml"):
        print("🚀 Initializing AmbedkarGPT...")
        
        # Load config
        with open(config_path, "r") as f:
            self.config = yaml.safe_load(f)
        
        # Load processed data
        print("📂 Loading knowledge graph and chunks...")
        self._load_data()
        
        # Initialize LLM
        print("🤖 Connecting to Ollama...")
        self.llm = OllamaClient(
            model=self.config["llm"]["model"],
            temperature=self.config["llm"].get("temperature", 0.1),
        )
        
        if not self.llm.is_available():
            raise RuntimeError("❌ Ollama is not available. Please start Ollama first.")
        
        # Initialize searchers
        print("🔍 Setting up retrieval systems...")
        self.local_searcher = LocalGraphSearch(
            self.graph,
            self.chunks,
            self.entities_data,
            tau_e=self.config["retrieval"]["tau_e"],
            tau_d=self.config["retrieval"]["tau_d"],
        )
        
        self.global_searcher = GlobalGraphSearch(
            self.community_summaries,
            self.chunks,
            self.entities_data,
        )
        
        # Initialize answer generator
        self.answer_gen = AnswerGenerator(
            self.llm,
            self.local_searcher,
            self.global_searcher,
        )
        
        print("✅ AmbedkarGPT ready!\n")

    def _load_data(self):
        """Load all preprocessed data."""
        # Knowledge graph
        with open("data/processed/knowledge_graph.pkl", "rb") as f:
            self.graph = pickle.load(f)
        
        # Chunks
        with open("data/processed/chunks.json", "r", encoding="utf-8") as f:
            self.chunks = json.load(f)
        
        # Entities
        with open("data/processed/entities_relationships.json", "r", encoding="utf-8") as f:
            data = json.load(f)
            self.entities_data = data["entities"]
        
        # Community summaries
        with open("data/processed/community_summaries.json", "r", encoding="utf-8") as f:
            self.community_summaries = json.load(f)
        
        print(f"   Loaded: {len(self.chunks)} chunks, {len(self.entities_data)} entities, "
              f"{len(self.community_summaries)} communities")

    def ask(
        self,
        question: str,
        method: str = "combined",
        history: Optional[str] = None,
    ) -> dict:
        """
        Ask a question about Dr. Ambedkar's works.
        
        Args:
            question: The question to ask
            method: "local", "global", or "combined" (default)
            history: Optional conversation history
            
        Returns:
            Dictionary with answer and metadata
        """
        if method == "local":
            result = self.answer_gen.generate_answer_local(question, history)
        elif method == "global":
            result = self.answer_gen.generate_answer_global(question)
        elif method == "combined":
            result = self.answer_gen.generate_answer_combined(question, history)
        else:
            raise ValueError(f"Unknown method: {method}")
        
        return result

    def interactive_demo(self):
        """Run interactive Q&A demo."""
        print("=" * 70)
        print("🎓 AmbedkarGPT - Interactive Q&A Demo")
        print("=" * 70)
        print("\nAsk questions about Dr. B.R. Ambedkar's works!")
        print("Commands:")
        print("  - Type your question and press Enter")
        print("  - Type 'method:<local|global|combined>' to change retrieval method")
        print("  - Type 'quit' or 'exit' to stop\n")
        
        method = "combined"
        history = None
        
        while True:
            try:
                user_input = input("❓ Question: ").strip()
                
                if not user_input:
                    continue
                
                if user_input.lower() in ["quit", "exit", "q"]:
                    print("\n👋 Goodbye!")
                    break
                
                if user_input.lower().startswith("method:"):
                    method = user_input.split(":")[1].strip()
                    print(f"✅ Switched to {method} retrieval\n")
                    continue
                
                print(f"\n🔍 Using {method} retrieval...")
                result = self.ask(user_input, method=method, history=history)
                
                print("\n" + "=" * 70)
                print("💡 Answer:")
                print(result["answer"])
                print("=" * 70)
                
                # Show sources
                if "entities" in result:
                    print(f"\n📌 Key entities: {', '.join([e['name'] for e in result['entities'][:3]])}")
                if "communities" in result:
                    print(f"📚 Relevant themes: {len(result['communities'])} communities")
                if "sources" in result:
                    print(f"📄 Sources: Chunks {result['sources'][:3]}")
                
                print()
                
                # Update history for next question
                history = user_input
                
            except KeyboardInterrupt:
                print("\n\n👋 Interrupted. Goodbye!")
                break
            except Exception as e:
                print(f"\n❌ Error: {e}\n")

    def demo_questions(self):
        """Run demo with predefined questions for interview."""
        demo_questions = [
            "What did Dr. Ambedkar say about the caste system?",
            "What were Dr. Ambedkar's views on social reform?",
            "How did Dr. Ambedkar critique Hindu social structures?",
            "What role did education play in Ambedkar's philosophy?",
            "What did Ambedkar say about untouchability?",
        ]
        
        print("=" * 70)
        print("🎓 AmbedkarGPT - Demo Questions")
        print("=" * 70)
        print("\nRunning 5 sample questions...\n")
        
        for i, question in enumerate(demo_questions, 1):
            print(f"\n{'='*70}")
            print(f"Question {i}: {question}")
            print('='*70)
            
            result = self.ask(question, method="combined")
            
            print("\n💡 Answer:")
            print(result["answer"])
            
            if "local_entities" in result:
                entities = [e["name"] for e in result["local_entities"][:3]]
                print(f"\n📌 Key entities: {', '.join(entities)}")
            
            print()
            input("Press Enter for next question...")


def main():
    """Main entry point for the demo."""
    import sys
    
    try:
        system = AmbedkarGPT()
        
        if len(sys.argv) > 1 and sys.argv[1] == "--demo":
            # Run predefined demo questions
            system.demo_questions()
        else:
            # Interactive mode
            system.interactive_demo()
            
    except Exception as e:
        print(f"❌ Error initializing system: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
