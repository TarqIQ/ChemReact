# feedback/collector.py

from datetime import datetime
import json
from typing import Dict

class FeedbackCollector:
    """Collect user feedback for continuous improvement"""
    
    def __init__(self, feedback_db_path="feedback.db"):
        self.db_path = feedback_db_path
    
    def record_feedback(
        self,
        query: str,
        response: str,
        evidence: list,
        rating: int,
        comments: str = ""
    ):
        """Record user feedback"""
        
        feedback_entry = {
            'timestamp': datetime.now().isoformat(),
            'query': query,
            'response': response,
            'evidence_count': len(evidence),
            'rating': rating,  # 1-5 scale
            'comments': comments
        }
        
        # Save to database
        self._save_feedback(feedback_entry)
        
        return feedback_entry
    
    def _save_feedback(self, entry):
        """Save feedback to database"""
        # Implementation depends on chosen database
        pass