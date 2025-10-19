import os
import pickle
import logging
from typing import List, Dict, Any, Optional
from dataclasses import dataclass
import numpy as np
from pathlib import Path

import fitz  # PyMuPDF
from PyPDF2 import PdfReader
from sentence_transformers import SentenceTransformer
import nltk
from nltk.tokenize import sent_tokenize
import tiktoken
import faiss
import joblib
import re
from stress_prediction import predict_stress


logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

@dataclass
class DocumentChunk:
    content: str
    page_number: int
    chunk_id: str
    source: str
    embedding: Optional[np.ndarray] = None

class PDFProcessor:
    def __init__(self):
        try:
            nltk.data.find('tokenizers/punkt_tab')
        except LookupError:
            nltk.download('punkt_tab')

    def extract_text_pymupdf(self, pdf_path: str) -> List[Dict[str, Any]]:
        try:
            doc = fitz.open(pdf_path)
            pages = []
            for page_num in range(len(doc)):
                page = doc.load_page(page_num)
                text = page.get_text()
                if text.strip():
                    pages.append({
                        'page_number': page_num + 1,
                        'content': text,
                        'char_count': len(text)
                    })
            doc.close()
            return pages
        except Exception as e:
            logger.error(f"Error extracting text with PyMuPDF: {e}")
            return []

    def extract_text_pypdf2(self, pdf_path: str) -> List[Dict[str, Any]]:
        try:
            reader = PdfReader(pdf_path)
            pages = []
            for page_num, page in enumerate(reader.pages):
                text = page.extract_text()
                if text and text.strip():
                    pages.append({
                        'page_number': page_num + 1,
                        'content': text,
                        'char_count': len(text)
                    })
            return pages
        except Exception as e:
            logger.error(f"Error extracting text with PyPDF2: {e}")
            return []

    def extract_text(self, pdf_path: str) -> List[Dict[str, Any]]:
        if not os.path.exists(pdf_path):
            raise FileNotFoundError(f"PDF file not found: {pdf_path}")
        pages = self.extract_text_pymupdf(pdf_path)
        if not pages:
            pages = self.extract_text_pypdf2(pdf_path)
        if not pages:
            raise ValueError("Could not extract text from PDF")
        return pages

class TextChunker:
    def __init__(self, chunk_size: int = 1000, overlap: int = 200, model_name: str = "gpt-3.5-turbo"):
        self.chunk_size = chunk_size
        self.overlap = overlap
        try:
            self.tokenizer = tiktoken.encoding_for_model(model_name)
        except:
            self.tokenizer = tiktoken.get_encoding("cl100k_base")

    def count_tokens(self, text: str) -> int:
        return len(self.tokenizer.encode(text))

    def chunk_by_sentences(self, text: str, page_number: int, source: str) -> List[DocumentChunk]:
        sentences = sent_tokenize(text)
        chunks = []
        current_chunk = ""
        chunk_id = 0

        for sentence in sentences:
            potential_chunk = current_chunk + " " + sentence if current_chunk else sentence
            if self.count_tokens(potential_chunk) <= self.chunk_size:
                current_chunk = potential_chunk
            else:
                if current_chunk:
                    chunks.append(DocumentChunk(current_chunk.strip(), page_number, f"{source}_page{page_number}_chunk{chunk_id}", source))
                    chunk_id += 1
                current_chunk = sentence

        if current_chunk:
            chunks.append(DocumentChunk(current_chunk.strip(), page_number, f"{source}_page{page_number}_chunk{chunk_id}", source))

        return chunks

    def chunk_document(self, pages: List[Dict[str, Any]], source: str) -> List[DocumentChunk]:
        all_chunks = []
        for page in pages:
            all_chunks.extend(self.chunk_by_sentences(page['content'], page['page_number'], source))
        return all_chunks

class EmbeddingGenerator:
    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        self.model = SentenceTransformer(model_name)

    def generate_embeddings(self, chunks: List[DocumentChunk]) -> List[DocumentChunk]:
        texts = [chunk.content for chunk in chunks]
        embeddings = self.model.encode(texts, show_progress_bar=True)
        for chunk, emb in zip(chunks, embeddings):
            chunk.embedding = emb
        return chunks

class VectorStore:
    def __init__(self, dimension: int = 384):
        self.index = faiss.IndexFlatIP(dimension)
        self.chunks: List[DocumentChunk] = []

    def add_chunks(self, chunks: List[DocumentChunk]):
        embeddings = np.array([c.embedding for c in chunks]).astype('float32')
        faiss.normalize_L2(embeddings)
        self.index.add(embeddings)
        self.chunks.extend(chunks)

    def search(self, query_embedding: np.ndarray, k: int = 5):
        query_embedding = query_embedding.astype('float32').reshape(1, -1)
        faiss.normalize_L2(query_embedding)
        scores, indices = self.index.search(query_embedding, k)
        return [(self.chunks[i], float(scores[0][j])) for j, i in enumerate(indices[0]) if i != -1]

class RAGSystem:
    def __init__(self, embedding_model="all-MiniLM-L6-v2", chunk_size=1000, chunk_overlap=200):
        self.pdf_processor = PDFProcessor()
        self.text_chunker = TextChunker(chunk_size=chunk_size, overlap=chunk_overlap)
        self.embedding_generator = EmbeddingGenerator(model_name=embedding_model)
        self.vector_store = VectorStore(dimension=384)

    def add_document(self, pdf_path):
        pages = self.pdf_processor.extract_text(pdf_path)
        chunks = self.text_chunker.chunk_document(pages, Path(pdf_path).stem)
        chunks = self.embedding_generator.generate_embeddings(chunks)
        self.vector_store.add_chunks(chunks)
        return True

    def query(self, question, top_k=5):
        query_embedding = self.embedding_generator.model.encode([question])[0]
        results = self.vector_store.search(query_embedding, k=top_k)
        if not results:
            return {"answer": "No relevant info found.", "sources": [], "confidence": 0.0}
        chunks = [r[0] for r in results]
        scores = [r[1] for r in results]

        combined_context = "\n\n".join(f"[Page {c.page_number}]: {c.content[:300]}" for c in chunks)

        return {
            "answer": combined_context,
            "sources": [{"page_number": c.page_number, "score": s} for c, s in results],
            "confidence": max(scores),
            "num_sources_used": len(chunks)
        }

    def save_system(self, path):
        with open(path, 'wb') as f:
            pickle.dump(self.vector_store, f)

    def load_system(self, path):
        with open(path, 'rb') as f:
            self.vector_store = pickle.load(f)


def main(text):
    
    dsm_code_map = {
    "ACUTE STRESS DISORDER": "308.3",
    "ADJUSTMENT DISORDER": "309.9",
    "PTSD": "309.81 (F43.10)",
    "PERSISTENT COMPLEX BEREAVEMENT": "F43.21",
    "WORK STRESS": "T73.3",
    "GENERALIZED ANXIETY": "300.02",
    "SOCIAL ANXIETY DISORDER": "300.23",
    "PANIC DISORDER": "300.01",
    "OBSESSIVE COMPULSIVE DISORDER": "300.3",
    "SPECIFIC PHOBIA": "300.29",
    "DEPERSONALIZATION/DEREALIZATION DISORDER": "300.6",
    "ACUTE ANXIETY REACTION": "F41.0"
}

# Initialize RAG system
    rag = RAGSystem(
        embedding_model="all-MiniLM-L6-v2",
        chunk_size=800,
        chunk_overlap=100
)

# Load DSM-5 document
    pdf_path = "DSM5_stress.pdf"
    if os.path.exists(pdf_path):
        success = rag.add_document(pdf_path)
        print(f"✓ Processed: {pdf_path}" if success else f"✗ Failed: {pdf_path}")

    rag.save_system("rag_system.pkl")

# Input from user
    input_text = text

# Predict stress type and level
    stress_type, stress_level = predict_stress(input_text)

# RAG query
    query = f"Input: {input_text}. Stress Type: {stress_type}. Stress Level: {stress_level}."
    result = rag.query(query, top_k=3)

# Print RAG result
    print(f"\nQuery: {query}\nAnswer:\n{result['answer']}\nConfidence: {result['confidence']:.3f}")

# Map DSM-5 code
    stress_key = stress_type.strip().upper()
    global dsm_code
    dsm_code = dsm_code_map.get(stress_key, "DSM-5 code not found")
    print(f"\nDSM-5 Code: {dsm_code}")

    return dsm_code

    
