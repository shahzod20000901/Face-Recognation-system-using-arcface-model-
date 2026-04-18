import os
import numpy as np
import faiss
from typing import List, Tuple, Optional, Dict
from app.core.config import settings
from app.core.gpu_config import gpu_config
import logging
import pickle

logger = logging.getLogger(__name__)


class FAISSService:
    def __init__(self):
        self.index = None
        self.gpu_index = None
        self.dimension = 512  # ArcFace embedding dimension
        self.index_path = settings.faiss_index_path
        self.metadata_path = settings.faiss_index_path + ".metadata"
        self.current_id = 0
        # Force CPU-only mode for stability on RTX 5070
        # GPU can be enabled later once FAISS/PyTorch compatibility is resolved
        self.use_gpu = False  # gpu_config.faiss_gpu_available
        self.gpu_resources = None
        self.id_to_vector = {}  # Mapping from vector_id to person info
        self.vector_to_id = {}  # Reverse mapping
        
        # Create directory if it doesn't exist
        os.makedirs(os.path.dirname(self.index_path), exist_ok=True)
        
        # Load metadata if exists
        self._load_metadata()
        
        # Initialize or load index
        self._initialize_index()
        
        # Move to GPU if available
        if self.use_gpu:
            self._move_to_gpu()
    
    def _load_metadata(self):
        """Load metadata from disk"""
        try:
            if os.path.exists(self.metadata_path):
                with open(self.metadata_path, 'rb') as f:
                    metadata = pickle.load(f)
                    self.current_id = metadata.get('current_id', 0)
                    self.id_to_vector = metadata.get('id_to_vector', {})
                    self.vector_to_id = metadata.get('vector_to_id', {})
                logger.info(f"Loaded metadata: {self.current_id} vectors, {len(self.id_to_vector)} mappings")
        except Exception as e:
            logger.warning(f"Could not load metadata: {e}")
            self.current_id = 0
            self.id_to_vector = {}
            self.vector_to_id = {}
    
    def _save_metadata(self):
        """Save metadata to disk"""
        try:
            metadata = {
                'current_id': self.current_id,
                'id_to_vector': self.id_to_vector,
                'vector_to_id': self.vector_to_id
            }
            with open(self.metadata_path, 'wb') as f:
                pickle.dump(metadata, f)
        except Exception as e:
            logger.error(f"Error saving metadata: {e}")
    
    def _initialize_index(self):
        """Initialize FAISS index with HNSW for scalability"""
        try:
            if os.path.exists(self.index_path):
                logger.info(f"Loading existing FAISS index from {self.index_path}")
                loaded_index = faiss.read_index(self.index_path)
                logger.info(f"Loaded index with {loaded_index.ntotal} vectors, type: {type(loaded_index).__name__}")
                
                # Check if index already has IDMap (supports add_with_ids)
                if hasattr(loaded_index, 'add_with_ids'):
                    logger.info("Loaded index supports add_with_ids")
                    self.index = loaded_index
                else:
                    # Wrap with IDMap2 to support add_with_ids
                    logger.info("Wrapping loaded index with IDMap2 for ID support")
                    self.index = faiss.IndexIDMap2(loaded_index)
            else:
                logger.info("Creating new FAISS index with HNSW for 5M+ scalability")
                # Use HNSW index for better performance with large datasets
                # M=32 for high recall, efConstruction=200 for build quality
                base_index = faiss.IndexHNSWFlat(self.dimension, 32)
                base_index.hnsw.efConstruction = 200
                base_index.hnsw.efSearch = 128
                # Wrap with IDMap2 to support custom IDs
                self.index = faiss.IndexIDMap2(base_index)
                logger.info("Created new HNSW index with ID mapping")
            
            # Log GPU status
            if self.use_gpu:
                logger.info(f"FAISS GPU is available with {gpu_config.faiss_gpu_count} GPU(s)")
            else:
                logger.info("FAISS will use CPU only")
                
        except Exception as e:
            logger.error(f"Error initializing FAISS index: {e}")
            raise
    
    def _move_to_gpu(self):
        """Move CPU index to GPU - DISABLED for stability on RTX 5070"""
        # GPU disabled due to FAISS compatibility issues with RTX 5070
        # Using CPU-only mode for stability
        logger.info("FAISS GPU mode disabled - using CPU for stability")
        self.use_gpu = False
        self.gpu_index = None
        
        # Original GPU code (disabled):
        # try:
        #     if self.use_gpu and self.index is not None:
        #         logger.info("Moving FAISS index to GPU...")
        #         self.gpu_resources = faiss.StandardGpuResources()
        #         self.gpu_index = faiss.index_cpu_to_gpu(self.gpu_resources, 0, self.index)
        #         logger.info("FAISS index moved to GPU successfully")
        # except Exception as e:
        #     logger.error(f"Error moving FAISS index to GPU: {e}")
        #     logger.warning("Falling back to CPU index")
        #     self.use_gpu = False
        #     self.gpu_index = None
    
    def _get_active_index(self):
        """Get the active index (GPU if available, else CPU)"""
        if self.use_gpu and self.gpu_index is not None:
            return self.gpu_index
        return self.index
    
    def _train_index_if_needed(self, vectors: np.ndarray):
        """Train the index if not already trained - HNSW doesn't need training"""
        # HNSW index doesn't require training, it's built incrementally
        pass
    
    def add_vectors(self, vectors: np.ndarray, person_ids: Optional[List[int]] = None) -> List[int]:
        """Add vectors to FAISS index with ID mapping"""
        try:
            logger.info(f"add_vectors called with shape: {vectors.shape}, person_ids: {person_ids}")
            
            # Ensure vectors are properly shaped
            vectors = vectors.astype('float32')
            if len(vectors.shape) == 1:
                vectors = vectors.reshape(1, -1)
            
            logger.info(f"Vectors reshaped to: {vectors.shape}")
            
            # Generate IDs for new vectors
            ids = np.array(range(self.current_id, self.current_id + len(vectors)), dtype=np.int64)
            logger.info(f"Generated IDs: {ids}")
            
            # Store mappings
            for i, vid in enumerate(ids):
                person_id = person_ids[i] if person_ids else None
                self.id_to_vector[int(vid)] = person_id
                if person_id is not None:
                    self.vector_to_id[person_id] = int(vid)
            
            logger.info(f"Mappings stored, getting active index...")
            
            # Get active index
            active_index = self._get_active_index()
            logger.info(f"Active index type: {type(active_index).__name__}, ntotal: {active_index.ntotal}")
            
            # Add vectors to index with IDs
            logger.info(f"Calling add_with_ids with vectors shape: {vectors.shape}, ids: {ids}")
            if hasattr(active_index, 'add_with_ids'):
                active_index.add_with_ids(vectors, ids)
                logger.info(f"add_with_ids completed successfully")
            else:
                active_index.add(vectors)
            
            self.current_id += len(vectors)
            
            # Sync CPU index if using GPU
            if self.use_gpu:
                self.index = faiss.index_gpu_to_cpu(self.gpu_index)
            
            # Save index and metadata
            self.save_index()
            self._save_metadata()
            
            logger.info(f"Added {len(vectors)} vectors to FAISS index (GPU: {self.use_gpu})")
            return ids.tolist()
            
        except Exception as e:
            logger.error(f"Error adding vectors to FAISS: {e}")
            raise
    
    def search_similar(self, query_vector: np.ndarray, k: int = 5) -> Tuple[np.ndarray, np.ndarray]:
        """Search for similar vectors with HNSW optimized search"""
        try:
            logger.info(f"search_similar called with query shape: {query_vector.shape}, k={k}")
            
            # Ensure query vector is properly shaped
            query_vector = query_vector.astype('float32')
            if len(query_vector.shape) == 1:
                query_vector = query_vector.reshape(1, -1)
            
            logger.info(f"Query vector reshaped to: {query_vector.shape}")
            
            # Get active index
            active_index = self._get_active_index()
            logger.info(f"Active index type: {type(active_index).__name__}, ntotal: {active_index.ntotal}")
            
            # Check if index is empty - return empty results
            if active_index.ntotal == 0:
                logger.info("Index is empty, returning empty search results")
                return np.array([]), np.array([])
            
            # Set HNSW search parameters for better recall
            if hasattr(active_index, 'hnsw'):
                active_index.hnsw.efSearch = 128  # Higher = better recall, slower
            
            # Search
            distances, indices = active_index.search(query_vector, k)
            
            # Convert L2 distances to cosine similarity
            # For normalized vectors: cosine_similarity = 1 - L2_distance^2 / 2
            similarities = 1 - (distances ** 2) / 2
            
            return similarities[0], indices[0]
            
        except Exception as e:
            logger.error(f"Error searching in FAISS: {e}")
            raise
    
    def remove_vectors(self, ids: List[int]):
        """Remove vectors by their IDs (requires index rebuild)"""
        # FAISS doesn't support efficient removal, so we need to rebuild
        # For now, we'll just mark this as not implemented
        # In production, you might want to use a different approach
        logger.warning("Vector removal not implemented in FAISS IVF+PQ")
        pass
    
    def save_index(self):
        """Save the index to disk"""
        try:
            faiss.write_index(self.index, self.index_path)
            self._save_metadata()
            logger.info(f"Saved FAISS index to {self.index_path}")
        except Exception as e:
            logger.error(f"Error saving FAISS index: {e}")
            raise
    
    def get_person_id_by_vector(self, vector_id: int) -> Optional[int]:
        """Get person ID by vector ID"""
        return self.id_to_vector.get(vector_id)
    
    def get_stats(self) -> Dict:
        """Get index statistics"""
        return {
            'total_vectors': self.get_vector_count(),
            'current_id': self.current_id,
            'gpu_enabled': self.is_gpu_enabled(),
            'dimension': self.dimension,
            'index_type': 'HNSW' if hasattr(self.index, 'hnsw') else 'Flat'
        }
    
    def get_vector_count(self) -> int:
        """Get the number of vectors in the index"""
        active_index = self._get_active_index()
        return active_index.ntotal if active_index else 0
    
    def is_gpu_enabled(self) -> bool:
        """Check if GPU is being used"""
        return self.use_gpu and self.gpu_index is not None
    
    def is_empty(self) -> bool:
        """Check if the index is empty"""
        return self.get_vector_count() == 0


# Global FAISS service instance
faiss_service = FAISSService()
