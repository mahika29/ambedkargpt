"""
Prompt templates for different RAG strategies
"""

class PromptTemplates:
    """Manages all prompt templates for the system"""
    
    def local_rag_prompt(self, question: str, context: str, history: str = None) -> str:
        """Prompt for local entity-based RAG"""
        history_text = f"\n\nPrevious context: {history}" if history else ""
        
        return f"""You are an expert on Dr. B.R. Ambedkar's works and philosophy. Answer the question based on the provided context.

Context from Dr. Ambedkar's writings:
{context}
{history_text}

Question: {question}

Instructions:
- Provide a clear, accurate answer based on the context
- Keep answer concise (2-4 sentences)
- ALWAYS cite sources by mentioning specific works when possible
- Use phrases like "In 'Annihilation of Caste', Ambedkar wrote..." or "According to 'Castes in India'..."
- If context doesn't contain the answer, say so

Answer:"""

    def global_rag_prompt(self, question: str, context: str, history: str = None) -> str:
        """Prompt for global community-based RAG"""
        history_text = f"\n\nPrevious context: {history}" if history else ""
        
        return f"""You are an expert on Dr. B.R. Ambedkar's works and philosophy. Answer the question based on thematic analysis.

Thematic context from Dr. Ambedkar's writings:
{context}
{history_text}

Question: {question}

Instructions:
- Provide a comprehensive answer based on the thematic context
- Keep answer concise (2-4 sentences)
- Reference the broader themes and concepts
- Cite sources when possible
- Connect different themes if relevant

Answer:"""

    def combined_rag_prompt(self, question: str, context: str, history: str = None) -> str:
        """Prompt for combined local+global RAG"""
        history_text = f"\n\nPrevious context: {history}" if history else ""
        
        return f"""You are an expert on Dr. B.R. Ambedkar's works and philosophy. Answer using both specific references and thematic understanding.

Context from Dr. Ambedkar's writings (entities and themes):
{context}
{history_text}

Question: {question}

Instructions:
- Provide a well-rounded answer combining specific details and broader themes
- Keep answer concise (2-4 sentences)
- CITE specific works and sources
- Be accurate and reference works when possible
- If uncertain, acknowledge limitations

Answer:"""
