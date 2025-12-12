import json
from typing import List, Dict, Any, Tuple
import spacy
from collections import defaultdict


class EntityExtractor:
    def __init__(self, model: str = "en_core_web_sm"):
        """
        Initialize spaCy NER model for entity extraction.
        Run: python -m spacy download en_core_web_sm (if not installed)
        """
        try:
            self.nlp = spacy.load(model)
        except OSError:
            print(f"⚠️  Model '{model}' not found. Downloading...")
            import subprocess
            subprocess.run(["python", "-m", "spacy", "download", model])
            self.nlp = spacy.load(model)

    def extract_entities(self, text: str) -> List[Dict[str, str]]:
        """
        Extract named entities from text using spaCy NER.
        
        Returns list of entities with their type and text.
        """
        doc = self.nlp(text)
        entities = []
        
        for ent in doc.ents:
            entities.append({
                "text": ent.text,
                "label": ent.label_,
                "start": ent.start_char,
                "end": ent.end_char,
            })
        
        return entities

    def extract_relationships(self, text: str) -> List[Tuple[str, str, str]]:
        """
        Extract simple relationships between entities using dependency parsing.
        Returns list of (entity1, relation, entity2) triples.
        """
        doc = self.nlp(text)
        relationships = []
        
        # Simple approach: find entities connected by verbs
        entities = {ent.text: ent for ent in doc.ents}
        
        for token in doc:
            if token.pos_ == "VERB":
                # Find subject and object entities
                subjects = [child for child in token.children if child.dep_ in ("nsubj", "nsubjpass")]
                objects = [child for child in token.children if child.dep_ in ("dobj", "pobj", "attr")]
                
                for subj in subjects:
                    for obj in objects:
                        # Check if they're entities or contain entities
                        subj_ent = self._find_entity_for_token(subj, entities)
                        obj_ent = self._find_entity_for_token(obj, entities)
                        
                        if subj_ent and obj_ent and subj_ent != obj_ent:
                            relationships.append((subj_ent, token.lemma_, obj_ent))
        
        return relationships

    def _find_entity_for_token(self, token, entities: Dict) -> str:
        """Helper to find if a token is part of an entity."""
        for ent_text in entities:
            if token.text in ent_text:
                return ent_text
        return None

    def process_chunks(self, chunks: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Process all chunks and extract entities and relationships.
        
        Returns:
            Dictionary with entities, relationships, and chunk mappings.
        """
        all_entities = defaultdict(lambda: {"type": None, "chunks": []})
        all_relationships = []
        
        for chunk in chunks:
            chunk_id = chunk["id"]
            text = chunk["text"]
            
            # Extract entities
            entities = self.extract_entities(text)
            for ent in entities:
                ent_text = ent["text"]
                all_entities[ent_text]["type"] = ent["label"]
                all_entities[ent_text]["chunks"].append(chunk_id)
            
            # Extract relationships
            relationships = self.extract_relationships(text)
            for subj, rel, obj in relationships:
                all_relationships.append({
                    "subject": subj,
                    "relation": rel,
                    "object": obj,
                    "chunk_id": chunk_id,
                })
        
        return {
            "entities": dict(all_entities),
            "relationships": all_relationships,
        }


if __name__ == "__main__":
    # Test entity extraction
    extractor = EntityExtractor()
    
    # Load chunks
    with open("data/processed/chunks.json", "r", encoding="utf-8") as f:
        chunks = json.load(f)
    
    print(f"Processing {len(chunks)} chunks...")
    result = extractor.process_chunks(chunks)
    
    print(f"✅ Extracted {len(result['entities'])} unique entities")
    print(f"✅ Extracted {len(result['relationships'])} relationships")
    
    # Save for next step
    with open("data/processed/entities_relationships.json", "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
        