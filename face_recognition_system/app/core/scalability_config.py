"""
Scalability configuration for 10M persons with 100M images
"""
import os
from typing import Dict, List

class ScalabilityConfig:
    """Configuration for large-scale face recognition system"""
    
    # Database configuration
    DB_POOL_SIZE = 50
    DB_MAX_OVERFLOW = 100
    DB_POOL_TIMEOUT = 30
    DB_POOL_RECYCLE = 3600
    
    # FAISS configuration for GPU
    FAISS_INDEX_TYPE = "HNSW"  # Hierarchical Navigable Small World
    FAISS_M = 16  # HNSW connectivity
    FAISS_EF_CONSTRUCTION = 200  # HNSW construction parameter
    FAISS_EF_SEARCH = 50  # HNSW search parameter
    
    # Multi-GPU configuration
    FAISS_NUM_GPUS = 4  # Number of GPUs to use
    FAISS_SHARD_SIZE = 2500000  # 2.5M embeddings per GPU
    
    # Hierarchical filtering
    AGE_GROUPS = [
        (0, 10), (11, 20), (21, 30), (31, 40), 
        (41, 50), (51, 60), (61, 70), (71, 100)
    ]
    
    # Cache configuration
    REDIS_HOT_EMBEDDINGS = 100000  # Number of hot embeddings to cache
    REDIS_QUERY_CACHE_TTL = 300  # 5 minutes
    
    # Performance targets
    FACE_DETECTION_TARGET_MS = 100
    EMBEDDING_EXTRACTION_TARGET_MS = 200
    SIMILARITY_SEARCH_TARGET_MS = 50
    TOTAL_QUERY_TARGET_MS = 350
    
    # Multi-image processing
    MAX_IMAGES_PER_PERSON = 50  # Increased from 10
    EMBEDDING_AVERAGING_STRATEGY = "weighted"  # weighted vs simple
    
    # Batch processing
    BATCH_SIZE = 1000  # For bulk operations
    PARALLEL_WORKERS = 8  # Number of parallel processing workers
    
    @classmethod
    def get_index_config(cls) -> Dict:
        """Get FAISS index configuration"""
        return {
            "index_type": cls.FAISS_INDEX_TYPE,
            "dimension": 512,
            "m": cls.FAISS_M,
            "ef_construction": cls.FAISS_EF_CONSTRUCTION,
            "ef_search": cls.FAISS_EF_SEARCH,
            "num_gpus": cls.FAISS_NUM_GPUS,
            "shard_size": cls.FAISS_SHARD_SIZE
        }
    
    @classmethod
    def get_hierarchical_filters(cls) -> List[str]:
        """Get hierarchical filter configuration"""
        return ["age_group", "gender", "department_id", "region_id"]

# Global configuration instance
scalability_config = ScalabilityConfig()
