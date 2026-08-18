import os
import json
import logging
import numpy as np
from typing import List, Dict, Optional, Tuple
from dotenv import load_dotenv

load_dotenv()
logger = logging.getLogger(__name__)

class PgVectorStore:
    """Vector database using PostgreSQL + pgvector with in-memory fallback"""
    
    def __init__(self, db_url: Optional[str] = None):
        self.db_url = db_url or os.getenv(
            'DATABASE_URL', 
            'postgresql://postgres:password@localhost:5432/rag_db'
        )
        self.conn = None
        self.use_fallback = False
        
        # In-memory fallback structures
        self.memory_documents = {}
        self.memory_chunks = []
        self.memory_conversations = []
        self.doc_id_counter = 1
        self.chunk_id_counter = 1
        
        self.connect()
        if not self.use_fallback:
            self._init_db()

    def connect(self):
        """Establish database connection or switch to in-memory fallback"""
        try:
            import psycopg2
            self.conn = psycopg2.connect(self.db_url)
            logger.info("✅ Connected to PostgreSQL")
            self.use_fallback = False
        except Exception as e:
            logger.warning(f"⚠️ Could not connect to PostgreSQL ({e}). Using in-memory fallback mode.")
            self.use_fallback = True
            self.conn = None

    def _init_db(self):
        """Create database tables and vector index if not exists"""
        if self.use_fallback or not self.conn:
            return

        cursor = self.conn.cursor()
        try:
            cursor.execute("CREATE EXTENSION IF NOT EXISTS vector;")
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS documents (
                    doc_id SERIAL PRIMARY KEY,
                    title VARCHAR(255) NOT NULL,
                    file_type VARCHAR(10),
                    file_path VARCHAR(500),
                    content TEXT,
                    upload_date TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                );
            """)
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS document_chunks (
                    chunk_id SERIAL PRIMARY KEY,
                    doc_id INTEGER REFERENCES documents(doc_id) ON DELETE CASCADE,
                    chunk_index INTEGER,
                    text TEXT NOT NULL,
                    embedding vector(384),
                    char_count INTEGER,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                );
            """)
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS conversations (
                    session_id VARCHAR(255),
                    turn_number INTEGER,
                    doc_id INTEGER REFERENCES documents(doc_id) ON DELETE CASCADE,
                    user_query TEXT,
                    ai_response TEXT,
                    used_chunks TEXT,
                    response_time FLOAT,
                    timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    PRIMARY KEY (session_id, turn_number)
                );
            """)
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS user_feedback (
                    id SERIAL PRIMARY KEY,
                    session_id VARCHAR(255),
                    turn_number INTEGER,
                    helpful BOOLEAN,
                    rating INTEGER,
                    feedback_text TEXT,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                );
            """)
            self.conn.commit()
            logger.info("✅ Database schema initialized")
        except Exception as e:
            self.conn.rollback()
            logger.error(f"Error initializing DB schema: {e}")
        finally:
            cursor.close()

    def store_document(self, title: str, file_type: str, file_path: str, content: str) -> int:
        """Store document metadata and return document ID"""
        if self.use_fallback or not self.conn:
            doc_id = self.doc_id_counter
            self.doc_id_counter += 1
            self.memory_documents[doc_id] = {
                'doc_id': doc_id,
                'title': title,
                'file_type': file_type,
                'file_path': file_path,
                'content': content
            }
            logger.info(f"Stored document '{title}' with ID {doc_id} (in-memory)")
            return doc_id

        cursor = self.conn.cursor()
        try:
            cursor.execute("""
                INSERT INTO documents (title, file_type, file_path, content)
                VALUES (%s, %s, %s, %s)
                RETURNING doc_id
            """, (title, file_type, file_path, content))
            
            doc_id = cursor.fetchone()[0]
            self.conn.commit()
            logger.info(f"Stored document '{title}' with ID {doc_id}")
            return doc_id
        except Exception as e:
            self.conn.rollback()
            logger.error(f"Error storing document: {e}")
            raise
        finally:
            cursor.close()

    def store_chunks(self, chunks: List[Dict]) -> None:
        """Store document chunks with embeddings"""
        if not chunks:
            return

        if self.use_fallback or not self.conn:
            for chunk in chunks:
                chunk_id = self.chunk_id_counter
                self.chunk_id_counter += 1
                doc_id = int(chunk['metadata']['doc_id']) if str(chunk['metadata']['doc_id']).isdigit() else chunk['metadata']['doc_id']
                self.memory_chunks.append({
                    'chunk_id': chunk_id,
                    'doc_id': doc_id,
                    'chunk_index': chunk['metadata']['chunk_index'],
                    'text': chunk['text'],
                    'embedding': np.array(chunk['embedding'], dtype=np.float32),
                    'char_count': chunk['metadata']['char_count']
                })
            logger.info(f"Stored {len(chunks)} chunks (in-memory)")
            return

        from psycopg2.extras import execute_values
        cursor = self.conn.cursor()
        try:
            data = []
            for chunk in chunks:
                doc_id = int(chunk['metadata']['doc_id'])
                data.append((
                    doc_id,
                    chunk['metadata']['chunk_index'],
                    chunk['text'],
                    chunk['embedding'],
                    chunk['metadata']['char_count']
                ))
            
            execute_values(cursor, """
                INSERT INTO document_chunks 
                (doc_id, chunk_index, text, embedding, char_count)
                VALUES %s
            """, data)
            
            self.conn.commit()
            logger.info(f"Stored {len(chunks)} chunks in pgvector")
        except Exception as e:
            self.conn.rollback()
            logger.error(f"Error storing chunks: {e}")
            raise
        finally:
            cursor.close()

    def semantic_search(self, query_embedding: List[float], 
                       doc_id: Optional[int] = None, top_k: int = 5) -> List[Dict]:
        """Search similar chunks using vector similarity"""
        if self.use_fallback or not self.conn:
            if not self.memory_chunks:
                return []
            
            query_vec = np.array(query_embedding, dtype=np.float32)
            query_norm = np.linalg.norm(query_vec)
            
            scored_chunks = []
            for chunk in self.memory_chunks:
                if doc_id is not None and str(chunk['doc_id']) != str(doc_id):
                    continue
                
                c_vec = chunk['embedding']
                c_norm = np.linalg.norm(c_vec)
                if query_norm > 0 and c_norm > 0:
                    similarity = float(np.dot(query_vec, c_vec) / (query_norm * c_norm))
                else:
                    similarity = 0.0
                    
                scored_chunks.append({
                    'chunk_id': chunk['chunk_id'],
                    'doc_id': chunk['doc_id'],
                    'chunk_index': chunk['chunk_index'],
                    'text': chunk['text'],
                    'char_count': chunk['char_count'],
                    'similarity': round(similarity, 4)
                })
            
            scored_chunks.sort(key=lambda x: x['similarity'], reverse=True)
            return scored_chunks[:top_k]

        cursor = self.conn.cursor()
        try:
            embedding_str = str(query_embedding)
            
            if doc_id is not None:
                query = """
                    SELECT chunk_id, doc_id, chunk_index, text, char_count,
                           1 - (embedding <=> %s::vector) as similarity
                    FROM document_chunks
                    WHERE doc_id = %s
                    ORDER BY embedding <=> %s::vector
                    LIMIT %s
                """
                cursor.execute(query, (embedding_str, doc_id, embedding_str, top_k))
            else:
                query = """
                    SELECT chunk_id, doc_id, chunk_index, text, char_count,
                           1 - (embedding <=> %s::vector) as similarity
                    FROM document_chunks
                    ORDER BY embedding <=> %s::vector
                    LIMIT %s
                """
                cursor.execute(query, (embedding_str, embedding_str, top_k))
            
            results = cursor.fetchall()
            
            formatted_results = []
            for row in results:
                formatted_results.append({
                    'chunk_id': row[0],
                    'doc_id': row[1],
                    'chunk_index': row[2],
                    'text': row[3],
                    'char_count': row[4],
                    'similarity': float(row[5])
                })
            
            return formatted_results
        except Exception as e:
            logger.error(f"Error in semantic search: {e}")
            return []
        finally:
            cursor.close()

    def get_chunk_by_id(self, chunk_id: int) -> Optional[Dict]:
        """Retrieve specific chunk by ID"""
        if self.use_fallback or not self.conn:
            for chunk in self.memory_chunks:
                if chunk['chunk_id'] == chunk_id:
                    return {
                        'chunk_id': chunk['chunk_id'],
                        'doc_id': chunk['doc_id'],
                        'text': chunk['text'],
                        'char_count': chunk['char_count']
                    }
            return None

        cursor = self.conn.cursor()
        try:
            cursor.execute("""
                SELECT chunk_id, doc_id, text, char_count
                FROM document_chunks
                WHERE chunk_id = %s
            """, (chunk_id,))
            
            row = cursor.fetchone()
            if row:
                return {
                    'chunk_id': row[0],
                    'doc_id': row[1],
                    'text': row[2],
                    'char_count': row[3]
                }
            return None
        finally:
            cursor.close()

    def store_conversation(self, session_id: str, turn_number: int, 
                          doc_id: int, query: str, response: str, 
                          used_chunks: List[int], response_time: float = 0.0) -> None:
        """Store conversation turn history"""
        if self.use_fallback or not self.conn:
            self.memory_conversations.append({
                'session_id': session_id,
                'turn_number': turn_number,
                'doc_id': doc_id,
                'user_query': query,
                'ai_response': response,
                'used_chunks': used_chunks,
                'response_time': response_time
            })
            return

        cursor = self.conn.cursor()
        try:
            cursor.execute("""
                INSERT INTO conversations 
                (session_id, turn_number, doc_id, user_query, ai_response, used_chunks, response_time)
                VALUES (%s, %s, %s, %s, %s, %s, %s)
                ON CONFLICT (session_id, turn_number) DO UPDATE
                SET user_query = EXCLUDED.user_query,
                    ai_response = EXCLUDED.ai_response,
                    used_chunks = EXCLUDED.used_chunks,
                    response_time = EXCLUDED.response_time
            """, (session_id, turn_number, doc_id, query, response, 
                  json.dumps(used_chunks), response_time))
            
            self.conn.commit()
        except Exception as e:
            if self.conn:
                self.conn.rollback()
            logger.error(f"Error storing conversation: {e}")
        finally:
            cursor.close()

    def close(self):
        """Close database connection"""
        if self.conn:
            self.conn.close()
            logger.info("Database connection closed")

if __name__ == "__main__":
    store = PgVectorStore()
    doc_id = store.store_document("Test Doc", ".txt", "/test.txt", "Sample content")
    print(f"Stored test doc ID: {doc_id}")
    store.close()
