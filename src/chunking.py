from typing import List, Dict
import logging

logger = logging.getLogger(__name__)

class DocumentChunker:
    """Split documents into semantic chunks with overlap"""
    
    def __init__(self, chunk_size: int = 500, overlap: int = 100):
        self.chunk_size = chunk_size
        self.overlap = overlap
    
    def _split_by_sentences(self, text: str, max_chunk_size: int) -> List[str]:
        """Split text by sentences for semantic preservation"""
        import re
        sentences = re.split(r'(?<=[.!?])\s+', text)
        
        chunks = []
        current_chunk = ""
        
        for sentence in sentences:
            if len(current_chunk) + len(sentence) <= max_chunk_size:
                current_chunk += sentence + " "
            else:
                if current_chunk:
                    chunks.append(current_chunk.strip())
                current_chunk = sentence + " "
        
        if current_chunk:
            chunks.append(current_chunk.strip())
        
        return chunks
    
    def _split_recursive(self, text: str, separators: List[str]) -> List[str]:
        """Recursively split text using different separators"""
        if not text:
            return []

        final_chunks = []
        separator = separators[-1]
        
        for s in separators:
            if s in text:
                separator = s
                break
        
        if separator != "":
            splits = text.split(separator)
        else:
            splits = list(text)
        
        good_splits = []
        for split in splits:
            if len(split) < self.chunk_size:
                good_splits.append(split)
            else:
                if good_splits:
                    merged = separator.join(good_splits)
                    final_chunks.append(merged)
                    good_splits = []
                
                if len(separators) > 1:
                    other_splits = self._split_recursive(split, separators[1:])
                    final_chunks.extend(other_splits)
                else:
                    final_chunks.append(split)
        
        if good_splits:
            merged = separator.join(good_splits)
            final_chunks.append(merged)
        
        return final_chunks
    
    def chunk_document(self, text: str, doc_id: str) -> List[Dict]:
        """Create chunks with metadata and optional overlap"""
        if not text or not text.strip():
            return []

        separators = ["\n\n", "\n", ". ", " ", ""]
        raw_chunks = self._split_recursive(text, separators)
        
        # Ensure chunks are non-empty
        raw_chunks = [c.strip() for c in raw_chunks if c and c.strip()]
        
        overlapped_chunks = []
        for i, chunk in enumerate(raw_chunks):
            metadata = {
                'chunk_id': f"{doc_id}_chunk_{i}",
                'doc_id': doc_id,
                'chunk_index': i,
                'char_count': len(chunk)
            }
            overlapped_chunks.append({
                'text': chunk,
                'metadata': metadata
            })
        
        logger.info(f"Created {len(overlapped_chunks)} chunks from document {doc_id}")
        return overlapped_chunks

if __name__ == "__main__":
    chunker = DocumentChunker(chunk_size=100, overlap=20)
    sample_text = "Python is an interpreted programming language. Machine learning is a branch of AI. Vector databases store embeddings."
    chunks = chunker.chunk_document(sample_text, "doc_1")
    print(f"Total chunks: {len(chunks)}")
    for c in chunks:
        print(c)
