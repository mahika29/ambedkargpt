import json
import re
from dataclasses import dataclass
from typing import List, Dict, Any

import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
from pypdf import PdfReader

from .buffer_merger import buffer_merge


@dataclass
class ChunkingConfig:
    buffer_size: int
    similarity_threshold: float  # θ on cosine distance
    max_chunk_tokens: int
    subchunk_tokens: int


class SemanticChunker:
    def __init__(self, config: ChunkingConfig, embed_model: str = "all-MiniLM-L6-v2") -> None:
        self.config = config
        self.model = SentenceTransformer(embed_model)

    # ---------- Token counting ----------

    def count_tokens(self, text: str) -> int:
        """
        Simple token counter using whitespace split (rough approximation).
        For production, use tiktoken, but this is fast and good enough for the demo.
        """
        return len(text.split())

    # ---------- PDF loading ----------

    def load_pdf_sentences(self, pdf_path: str) -> List[str]:
        """
        Load the PDF and split it into simple sentences.
        This corresponds to Split(d) -> S in Algorithm 1.
        """
        reader = PdfReader(pdf_path)
        pages_text: List[str] = []

        for page in reader.pages:
            text = page.extract_text()
            if text:
                pages_text.append(text)

        full_text = "\n".join(pages_text)

        # Simple sentence split; can be improved later with spaCy if needed.
        raw_sentences = full_text.replace("\n", " ").split(".")
        sentences = [s.strip() for s in raw_sentences if s.strip()]

        return sentences

    # ---------- Embeddings ----------

    def embed_sentences(self, sentences: List[str]) -> np.ndarray:
        """
        Compute sentence embeddings for the buffered sentences (Ŝ in Algorithm 1).
        """
        embeddings = self.model.encode(sentences, convert_to_numpy=True, show_progress_bar=False)
        return embeddings

    # ---------- Split chunk with overlap (Equation 2) ----------

    def split_with_overlap(self, text: str, max_tokens: int, overlap_tokens: int) -> List[str]:
        """
        Split a large chunk into smaller overlapping sub-chunks.
        Implements Equation 2 from the SemRAG paper:
        g = ∪ gj where gj ∩ gj+1 ≠ ∅, |gj| ≤ 1024, |gj ∩ gj+1| = 128
        """
        words = text.split()
        total_tokens = len(words)

        if total_tokens <= max_tokens:
            return [text]

        sub_chunks: List[str] = []
        start = 0

        while start < total_tokens:
            end = start + max_tokens
            sub_chunk_words = words[start:end]
            sub_chunks.append(" ".join(sub_chunk_words))

            # Move forward by (max_tokens - overlap_tokens) to create overlap
            start += (max_tokens - overlap_tokens)

        return sub_chunks

    # ---------- Core semantic chunking (Algorithm 1) ----------

    def semantic_chunk(self, sentences: List[str]) -> List[Dict[str, Any]]:
        """
        Implement Algorithm 1 from SemRAG:
        - BufferMerge(S, b)
        - Compute embeddings
        - Cosine distance between adjacent neighbours
        - Group into chunks while distance < θ
        - Enforce token limits with overlapping sub-chunks
        """
        cfg = self.config

        # 1. Buffer merge
        buffered_sentences = buffer_merge(sentences, cfg.buffer_size)

        if not buffered_sentences:
            return []

        # 2. Embeddings
        embeddings = self.embed_sentences(buffered_sentences)

        # 3. Group into chunks based on cosine distance
        chunks: List[List[str]] = []
        current_chunk: List[str] = []

        for i in range(len(buffered_sentences)):
            if not current_chunk:
                current_chunk.append(buffered_sentences[i])
                continue

            # cosine distance = 1 - cosine_similarity
            sim = cosine_similarity(
                embeddings[i - 1].reshape(1, -1),
                embeddings[i].reshape(1, -1),
            )[0][0]
            distance = 1.0 - sim

            if distance < cfg.similarity_threshold:
                # Same semantic group
                current_chunk.append(buffered_sentences[i])
            else:
                # New chunk boundary
                chunks.append(current_chunk)
                current_chunk = [buffered_sentences[i]]

        if current_chunk:
            chunks.append(current_chunk)

        # 4. Build result objects with token enforcement (Algorithm 1 lines 13-15)
        result: List[Dict[str, Any]] = []
        chunk_id = 0

        for chunk_sents in chunks:
            text = " ".join(chunk_sents)
            token_count = self.count_tokens(text)

            if token_count > cfg.max_chunk_tokens:
                # Split into overlapping sub-chunks
                sub_chunks = self.split_with_overlap(
                    text,
                    cfg.max_chunk_tokens,
                    cfg.subchunk_tokens,
                )
                for sub_text in sub_chunks:
                    result.append(
                        {
                            "id": chunk_id,
                            "text": sub_text,
                            "token_count": self.count_tokens(sub_text),
                        }
                    )
                    chunk_id += 1
            else:
                result.append(
                    {
                        "id": chunk_id,
                        "text": text,
                        "token_count": token_count,
                    }
                )
                chunk_id += 1

        return result

    # ---------- Saving ----------

    def save_chunks(self, chunks: List[Dict[str, Any]], output_path: str) -> None:
        """
        Save chunks as JSON to data/processed/chunks.json as described in the assignment.
        """
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(chunks, f, ensure_ascii=False, indent=2)


# ---------- Convenience runner ----------

def build_chunks_from_pdf(pdf_path: str, output_path: str, config: ChunkingConfig) -> None:
    chunker = SemanticChunker(config)
    sentences = chunker.load_pdf_sentences(pdf_path)
    chunks = chunker.semantic_chunk(sentences)
    chunker.save_chunks(chunks, output_path)
    print(f"✅ Created {len(chunks)} semantic chunks -> {output_path}")


if __name__ == "__main__":
    # Temporary manual config; later this will read from config.yaml.
    cfg = ChunkingConfig(
        buffer_size=2,
        similarity_threshold=0.3,
        max_chunk_tokens=1024,
        subchunk_tokens=128,
    )

    build_chunks_from_pdf(
        pdf_path="data/Ambedkar_book.pdf",
        output_path="data/processed/chunks.json",
        config=cfg,
    )
