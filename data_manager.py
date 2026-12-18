"""
Data Manager for Agent Tool Communication
Handles DataFrame storage and reference passing between tools
"""

import pandas as pd
import time
from typing import Dict, Any, Optional
import threading

class DataManager:
    """Singleton that manages data passed between tools"""
    _instance = None
    _lock = threading.Lock()
    
    def __new__(cls):
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = super(DataManager, cls).__new__(cls)
                    cls._instance._data_store = {}
                    cls._instance._counter = 0
        return cls._instance
    
    def store_dataframe(self, df: pd.DataFrame, description: str = "") -> str:
        """Store a DataFrame and return a reference ID"""
        with self._lock:
            self._counter += 1
            data_id = f"df_{self._counter}"
            self._data_store[data_id] = {
                'data': df.copy(),  # Create a copy to avoid mutation
                'description': description,
                'timestamp': time.time(),
                'shape': df.shape
            }
            return data_id
    
    def get_dataframe(self, data_id: str) -> Optional[pd.DataFrame]:
        """Get a DataFrame by ID"""
        if data_id in self._data_store:
            return self._data_store[data_id]['data']
        return None
    
    def get_summary(self, data_id: str) -> Dict:
        """Get a data summary (for the LLM)"""
        if data_id in self._data_store:
            info = self._data_store[data_id]
            return {
                'data_id': data_id,
                'description': info['description'],
                'shape': info['shape'],
                'columns': list(info['data'].columns) if hasattr(info['data'], 'columns') else [],
                'timestamp': info['timestamp']
            }
        return {'error': f"Data ID {data_id} not found"}
    
    def remove(self, data_id: str) -> bool:
        """Drop a single ref to free memory. Returns whether it was present.
        Used to discard the intermediate simulation DataFrame that every
        calibration DE candidate evaluation produces: once its objective has
        been computed the df is useless, and keeping them lets thousands pile
        up in data_manager (the cause of the runaway memory/disk blow-up)."""
        with self._lock:
            if data_id in self._data_store:
                del self._data_store[data_id]
                return True
            return False

    def cleanup_old_data(self, max_age_seconds: int = 3600):
        """Clean up expired data"""
        current_time = time.time()
        expired_keys = [
            key for key, value in self._data_store.items()
            if current_time - value['timestamp'] > max_age_seconds
        ]
        for key in expired_keys:
            del self._data_store[key]
    
    def get_all_refs(self) -> Dict[str, Dict]:
        """Get a summary of all data references"""
        return {
            data_id: self.get_summary(data_id) 
            for data_id in self._data_store.keys()
        }

# Global singleton instance
data_manager = DataManager()