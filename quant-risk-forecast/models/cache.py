"""
Model Cache Manager for Module 5.

Implements an in-memory caching mechanism to ensure expert models
are never loaded twice into GPU/CPU memory.
"""

import logging
import gc
import os
import threading
from typing import Dict, Any, Optional

import torch

logger = logging.getLogger("quant_risk.models.cache")


class ModelCache:
    """
    Thread-safe singleton cache to store and reuse loaded TimesFM base model and research artifacts.
    """

    _instance: Optional["ModelCache"] = None
    _lock = threading.Lock()
    _cache: Dict[str, Any] = {}

    def __new__(cls) -> "ModelCache":
        with cls._lock:
            if cls._instance is None:
                cls._instance = super(ModelCache, cls).__new__(cls)
                cls._instance._cache = {}
            return cls._instance

    def get(self, key: str) -> Optional[Any]:
        """Retrieve a model from cache by key, or return None if not cached."""
        key = key.lower()
        with self._lock:
            if key in self._cache:
                logger.info(f"[ModelCache] Reusing cached model: '{key}'")
                return self._cache[key]
            return None

    def set(self, key: str, model: Any) -> None:
        """Store a model in cache with the given key."""
        key = key.lower()
        with self._lock:
            self._cache[key] = model
            logger.info(f"[ModelCache] Cached model under key: '{key}'")

    def has(self, key: str) -> bool:
        """Check if a model exists in cache."""
        key = key.lower()
        with self._lock:
            return key in self._cache

    def clear(self) -> None:
        """Clear all cached models and free device memory."""
        with self._lock:
            self._cache.clear()
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            logger.info("[ModelCache] Cache cleared and device memory freed.")

    def get_memory_usage(self) -> str:
        """
        Return a formatted string representing current memory usage
        (CUDA VRAM if available, and CPU RAM).
        """
        memory_str = []
        if torch.cuda.is_available():
            allocated = torch.cuda.memory_allocated() / (1024 ** 2)
            reserved = torch.cuda.memory_reserved() / (1024 ** 2)
            memory_str.append(f"GPU VRAM Allocated: {allocated:.2f} MB (Reserved: {reserved:.2f} MB)")
        
        # CPU RAM usage check via psutil if available
        try:
            import psutil
            process = psutil.Process(os.getpid())
            ram_mb = process.memory_info().rss / (1024 ** 2)
            memory_str.append(f"CPU RAM: {ram_mb:.2f} MB")
        except ImportError:
            pass

        return " | ".join(memory_str) if memory_str else "Memory usage unavailable"


# Global singleton instance
cache = ModelCache()
