"""
Memory Module
Manages conversation memory and context for the agent
"""
from typing import Dict, List, Any, Optional
import json
from datetime import datetime
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class AgentMemory:
    """
    Manages conversation history and context for the CPG decision agent
    """
    
    def __init__(self, max_history: int = 10):
        """
        Initialize Agent Memory
        
        Parameters:
        -----------
        max_history : int
            Maximum number of interactions to remember
        """
        self.max_history = max_history
        self.conversation_history: List[Dict[str, Any]] = []
        self.context = {}
        self.session_start = datetime.now()
        
        logger.info("✓ Agent Memory initialized")
    
    def add_interaction(self, 
                       query: str,
                       response: Any,
                       tool_used: Optional[str] = None,
                       metadata: Optional[Dict] = None):
        """
        Add an interaction to memory
        
        Parameters:
        -----------
        query : str
            User query
        response : Any
            Agent response
        tool_used : str
            Tool that was used
        metadata : dict
            Additional metadata
        """
        interaction = {
            'timestamp': datetime.now().isoformat(),
            'query': query,
            'response': response if isinstance(response, str) else str(response),
            'tool_used': tool_used,
            'metadata': metadata or {}
        }
        
        self.conversation_history.append(interaction)
        
        # Keep only recent history
        if len(self.conversation_history) > self.max_history:
            self.conversation_history = self.conversation_history[-self.max_history:]
        
        logger.debug(f"Added interaction to memory: {query[:50]}...")
    
    def get_recent_history(self, n: int = 5) -> List[Dict[str, Any]]:
        """
        Get recent conversation history
        
        Parameters:
        -----------
        n : int
            Number of recent interactions
        
        Returns:
        --------
        list : Recent interactions
        """
        return self.conversation_history[-n:]
    
    def get_full_history(self) -> List[Dict[str, Any]]:
        """Get full conversation history"""
        return self.conversation_history
    
    def update_context(self, key: str, value: Any):
        """
        Update context with new information
        
        Parameters:
        -----------
        key : str
            Context key
        value : Any
            Context value
        """
        self.context[key] = value
        logger.debug(f"Updated context: {key}")
    
    def get_context(self, key: Optional[str] = None) -> Any:
        """
        Get context value
        
        Parameters:
        -----------
        key : str
            Context key (None = return all context)
        
        Returns:
        --------
        Context value or full context dict
        """
        if key:
            return self.context.get(key)
        return self.context
    
    def get_summary(self) -> Dict[str, Any]:
        """
        Get memory summary
        
        Returns:
        --------
        dict : Summary of memory state
        """
        return {
            'session_start': self.session_start.isoformat(),
            'total_interactions': len(self.conversation_history),
            'context_keys': list(self.context.keys()),
            'recent_topics': self._extract_recent_topics()
        }
    
    def _extract_recent_topics(self) -> List[str]:
        """Extract topics from recent queries"""
        topics = set()
        for interaction in self.conversation_history[-5:]:
            query = interaction['query'].lower()
            
            if 'trend' in query:
                topics.add('trends')
            if any(word in query for word in ['anomaly', 'outlier']):
                topics.add('anomalies')
            if 'store' in query:
                topics.add('stores')
            if 'category' in query or 'product' in query:
                topics.add('categories')
            if 'promo' in query or 'discount' in query:
                topics.add('promotions')
            if 'price' in query:
                topics.add('pricing')
        
        return list(topics)
    
    def clear_history(self):
        """Clear conversation history"""
        self.conversation_history = []
        logger.info("Conversation history cleared")
    
    def clear_context(self):
        """Clear context"""
        self.context = {}
        logger.info("Context cleared")
    
    def reset(self):
        """Reset memory completely"""
        self.conversation_history = []
        self.context = {}
        self.session_start = datetime.now()
        logger.info("Memory reset")
    
    def export_session(self, filepath: str):
        """
        Export session to JSON file
        
        Parameters:
        -----------
        filepath : str
            Path to save session
        """
        session_data = {
            'session_start': self.session_start.isoformat(),
            'conversation_history': self.conversation_history,
            'context': self.context
        }
        
        with open(filepath, 'w') as f:
            json.dump(session_data, f, indent=2)
        
        logger.info(f"Session exported to {filepath}")
    
    def import_session(self, filepath: str):
        """
        Import session from JSON file
        
        Parameters:
        -----------
        filepath : str
            Path to load session from
        """
        with open(filepath, 'r') as f:
            session_data = json.load(f)
        
        self.session_start = datetime.fromisoformat(session_data['session_start'])
        self.conversation_history = session_data['conversation_history']
        self.context = session_data['context']
        
        logger.info(f"Session imported from {filepath}")


class SharedContext:
    """
    Shared context for multi-agent scenarios
    """
    
    def __init__(self):
        self.data = {}
        self.locks = {}
    
    def set(self, key: str, value: Any):
        """Set shared value"""
        self.data[key] = value
    
    def get(self, key: str, default: Any = None) -> Any:
        """Get shared value"""
        return self.data.get(key, default)
    
    def has(self, key: str) -> bool:
        """Check if key exists"""
        return key in self.data
    
    def remove(self, key: str):
        """Remove key"""
        if key in self.data:
            del self.data[key]
    
    def clear(self):
        """Clear all shared data"""
        self.data = {}


# Convenience functions
def create_memory(max_history: int = 10) -> AgentMemory:
    """Factory function to create agent memory"""
    return AgentMemory(max_history=max_history)
