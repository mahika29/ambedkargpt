"""
Answer Generator - orchestrates retrieval and LLM generation
"""
from typing import Dict, Any, Optional
from .llm_client import OllamaClient
from ..retrieval.local_search import LocalGraphSearch
from ..retrieval.global_search import GlobalGraphSearch
from .prompt_templates import PromptTemplates


class AnswerGenerator:
    def __init__(
        self,
        llm_client: OllamaClient,
        local_searcher: LocalGraphSearch,
        global_searcher: GlobalGraphSearch
    ):
        self.llm = llm_client
        self.local_searcher = local_searcher
        self.global_searcher = global_searcher
        self.prompt_templates = PromptTemplates()
    
    def ask(self, question: str, method: str = "combined", history: Optional[str] = None) -> Dict[str, Any]:
        """Main entry point for asking questions"""
        
        if method == "local":
            return self._local_search_answer(question, history)
        elif method == "global":
            return self._global_search_answer(question, history)
        else:  # combined
            return self._combined_search_answer(question, history)
    
    def _local_search_answer(self, question: str, history: Optional[str] = None) -> Dict[str, Any]:
        """
        Local search using entity-based retrieval
        """
        try:
            # Get local search results
            local_results = self.local_searcher.search(question, history, top_k=5)
            
            # Format context
            context = self._format_chunks(local_results["chunks"])
            
            # Generate prompt
            prompt = self.prompt_templates.local_rag_prompt(question, context, history)
            
            # Get LLM answer
            answer = self.llm.generate(prompt)
            
            return {
                "answer": answer,
                "method": "local",
                "local_entities": local_results["entities"],
                "metadata": {"entities": local_results["entities"]}
            }
        except Exception as e:
            return {
                "answer": f"Error in local search: {str(e)}",
                "method": "local",
                "local_entities": [],
                "metadata": {"entities": []}
            }
    
    def _global_search_answer(self, question: str, history: Optional[str] = None) -> Dict[str, Any]:
        """
        Global search using community-based retrieval
        """
        try:
            # Get global search results
            global_results = self.global_searcher.search(
                question, 
                history, 
                top_k_communities=3, 
                top_k_chunks=5
            )
            
            # Format context
            context = self._format_chunks(global_results["chunks"])
            
            # Generate prompt
            prompt = self.prompt_templates.global_rag_prompt(question, context, history)
            
            # Get LLM answer
            answer = self.llm.generate(prompt)
            
            return {
                "answer": answer,
                "method": "global",
                "global_communities": global_results["communities"],
                "metadata": {"entities": []}
            }
        except Exception as e:
            return {
                "answer": f"Error in global search: {str(e)}",
                "method": "global",
                "global_communities": [],
                "metadata": {"entities": []}
            }
    
    def _combined_search_answer(self, question: str, history: Optional[str] = None) -> Dict[str, Any]:
        """
        Combined search using both local and global retrieval
        OPTIMIZED: Uses fewer chunks to reduce LLM processing time
        """
        try:
            # Get both local and global results (REDUCED CHUNKS FOR SPEED!)
            local_results = self.local_searcher.search(question, history, top_k=2)
            global_results = self.global_searcher.search(
                question, 
                history, 
                top_k_communities=1, 
                top_k_chunks=2
            )
            
            # Combine chunks (only 4 total: 2 local + 2 global)
            all_chunks = local_results["chunks"][:2] + global_results["chunks"][:2]
            context = self._format_chunks(all_chunks)
            
            # Generate prompt
            prompt = self.prompt_templates.combined_rag_prompt(question, context, history)
            
            # Get LLM answer
            answer = self.llm.generate(prompt)
            
            return {
                "answer": answer,
                "method": "combined",
                "local_entities": local_results["entities"],
                "global_communities": global_results["communities"],
                "metadata": {"entities": local_results["entities"]}
            }
        except Exception as e:
            return {
                "answer": f"Error in combined search: {str(e)}",
                "method": "combined",
                "local_entities": [],
                "global_communities": [],
                "metadata": {"entities": []}
            }
    
    def _format_chunks(self, chunks):
        """
        Format chunks into readable context for LLM
        """
        formatted = []
        for i, chunk_data in enumerate(chunks, 1):
            try:
                # Handle both dict formats
                chunk = chunk_data.get("chunk", chunk_data)
                text = chunk.get("text", "")
                
                if text:
                    formatted.append(f"[{i}] {text}")
            except (AttributeError, TypeError):
                # Skip malformed chunks
                continue
        
        return "\n\n".join(formatted)
