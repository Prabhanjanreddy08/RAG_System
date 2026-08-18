from typing import List, Dict, Optional
import logging
from datetime import datetime

logger = logging.getLogger(__name__)

class ConversationManager:
    """Manage multi-turn conversations with sliding context memory"""
    
    def __init__(self, vector_store=None):
        self.vector_store = vector_store
        self.conversations = {}
    
    def create_session(self, session_id: str, doc_id: int) -> Dict:
        """Create new conversation session"""
        self.conversations[session_id] = {
            'doc_id': doc_id,
            'created_at': datetime.now(),
            'turns': [],
            'context_window': []
        }
        logger.info(f"Created session: {session_id} for doc_id: {doc_id}")
        return self.conversations[session_id]
    
    def add_turn(self, session_id: str, query: str, response: str, 
                chunks: List[Dict], response_time: float = 0.0) -> Dict:
        """Add conversation turn and sync with vector store if available"""
        if session_id not in self.conversations:
            self.create_session(session_id, doc_id=chunks[0]['doc_id'] if chunks else 1)
        
        turn_number = len(self.conversations[session_id]['turns']) + 1
        used_chunk_ids = [c['chunk_id'] for c in chunks]
        
        turn = {
            'turn_number': turn_number,
            'timestamp': datetime.now(),
            'query': query,
            'response': response,
            'used_chunks': used_chunk_ids,
            'retrieved_chunks_count': len(chunks),
            'response_time': response_time
        }
        
        self.conversations[session_id]['turns'].append(turn)
        self._update_context_window(session_id)
        
        if self.vector_store:
            try:
                doc_id = self.conversations[session_id]['doc_id']
                self.vector_store.store_conversation(
                    session_id, turn_number, doc_id, query, response, used_chunk_ids, response_time
                )
            except Exception as e:
                logger.error(f"Error persisting conversation turn to database: {e}")

        logger.info(f"Added turn {turn_number} to session {session_id}")
        return turn
    
    def _update_context_window(self, session_id: str):
        """Update sliding context window for current session (last 3 turns)"""
        turns = self.conversations[session_id]['turns']
        context_window = []
        for turn in turns[-3:]:
            context_window.append(f"Q: {turn['query']}\nA: {turn['response']}\n")
        self.conversations[session_id]['context_window'] = context_window
    
    def get_context_window(self, session_id: str) -> str:
        """Get sliding conversation history string"""
        if session_id not in self.conversations:
            return ""
        
        history = self.conversations[session_id]['context_window']
        if not history:
            return ""
            
        context = "Previous Conversation History:\n" + "=" * 40 + "\n"
        context += "\n".join(history)
        return context
    
    def get_session_summary(self, session_id: str) -> Dict:
        """Get session statistics and history details"""
        if session_id not in self.conversations:
            return {}
        
        session = self.conversations[session_id]
        turns = session['turns']
        
        avg_chunks = (
            sum(t['retrieved_chunks_count'] for t in turns) / len(turns) 
            if turns else 0.0
        )
        
        return {
            'session_id': session_id,
            'total_turns': len(turns),
            'created_at': session['created_at'].isoformat() if isinstance(session['created_at'], datetime) else str(session['created_at']),
            'document_id': session['doc_id'],
            'queries': [t['query'] for t in turns],
            'avg_chunks_retrieved': round(avg_chunks, 2),
            'history': turns
        }
