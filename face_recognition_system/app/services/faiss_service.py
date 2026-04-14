import os
import numpy as np
import faiss
from typing import List, Tuple, Optional
from app.core.config import settings
from app.core.gpu_config import gpu_config
import logging

logger = logging.getLogger(__name__)


class FAISSService:
    def __init__(self):
        self.index = None
        self.gpu_index = None
        self.dimension = 512  # ArcFace embedding dimension
        self.index_path = settings.faiss_index_path
        self.current_id = 0
        self.use_gpu = gpu_config.faiss_gpu_available
        self.gpu_resources = None
        
        # Create directory if it doesn't exist
        os.makedirs(os.path.dirname(self.index_path), exist_ok=True)
        
        # Initialize or load index
        self._initialize_index()
        
        # Move to GPU if available
        if self.use_gpu:
            self._move_to_gpu()
    
    def _initialize_index(self):
        """Initialize FAISS index with IndexFlatL2 for simplicity"""
        try:
            if os.path.exists(self.index_path):
                logger.info(f"Loading existing FAISS index from {self.index_path}")
                self.index = faiss.read_index(self.index_path)
                self.current_id = self.index.ntotal
                logger.info(f"Loaded index with {self.current_id} vectors")
            else:
                logger.info("Creating new FAISS index")
                # Create simple IndexFlatL2 without ID mapping
                self.index = faiss.IndexFlatL2(self.dimension)
                self.current_id = 0
                logger.info("Created new IndexFlatL2")
            
            # Log GPU status
            if self.use_gpu:
                logger.info(f"FAISS GPU is available with {gpu_config.faiss_gpu_count} GPU(s)")
            else:
                logger.info("FAISS will use CPU only")
                
        except Exception as e:
            logger.error(f"Error initializing FAISS index: {e}")
            raise
    
    def _move_to_gpu(self):
        """Move CPU index to GPU"""
        try:
            if self.use_gpu and self.index is not None:
                logger.info("Moving FAISS index to GPU...")
                self.gpu_resources = faiss.StandardGpuResources()
                # Use GPU 0 for now
                self.gpu_index = faiss.index_cpu_to_gpu(self.gpu_resources, 0, self.index)
                logger.info("FAISS index moved to GPU successfully")
        except Exception as e:
            logger.error(f"Error moving FAISS index to GPU: {e}")
            logger.warning("Falling back to CPU index")
            self.use_gpu = False
            self.gpu_index = None
    
    def _get_active_index(self):
        """Get the active index (GPU if available, else CPU)"""
        if self.use_gpu and self.gpu_index is not None:
            return self.gpu_index
        return self.index
    
    def _train_index_if_needed(self, vectors: np.ndarray):
        """Train the index if not already trained"""
        if not hasattr(self, 'is_trained') or not self.is_trained:
            if len(vectors) < 1000:
                # If we don't have enough vectors for training, create a simple index
                logger.info("Not enough vectors for IVF+PQ training, using FlatL2 index")
                self.index = faiss.IndexFlatL2(self.dimension)
            else:
                logger.info("Training FAISS index")
                self.index.train(vectors)
                self.is_trained = True
    
    def add_vectors(self, vectors: np.ndarray) -> List[int]:
        """Add vectors to FAISS index"""
        try:
            # Ensure vectors are properly shaped
            vectors = vectors.astype('float32')
            if len(vectors.shape) == 1:
                vectors = vectors.reshape(1, -1)
            
            # Generate IDs for new vectors
            ids = list(range(self.current_id, self.current_id + len(vectors)))
            
            # Get active index
            active_index = self._get_active_index()
            
            # Add vectors to index - use simple add for IndexFlatL2
            active_index.add(vectors)
            self.current_id += len(vectors)
            
            # Sync CPU index if using GPU
            if self.use_gpu:
                self.index = faiss.index_gpu_to_cpu(self.gpu_index)
            
            # Save index
            self.save_index()
            
            logger.info(f"Added {len(vectors)} vectors to FAISS index (GPU: {self.use_gpu})")
            return ids
            
        except Exception as e:
            logger.error(f"Error adding vectors to FAISS: {e}")
            raise
    
    def search_similar(self, query_vector: np.ndarray, k: int = 3) -> Tuple[np.ndarray, np.ndarray]:
        """Search for similar vectors"""
        try:
            # Ensure query vector is properly shaped
            query_vector = query_vector.astype('float32')
            if len(query_vector.shape) == 1:
                query_vector = query_vector.reshape(1, -1)
            
            # Get active index
            active_index = self._get_active_index()
            
            # Set search parameters for IVF+PQ
            if hasattr(active_index, 'nlist'):
                nprobe = min(100, active_index.nlist)  # number of clusters to visit
                active_index.nprobe = nprobe
            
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
            logger.info(f"Saved FAISS index to {self.index_path}")
        except Exception as e:
            logger.error(f"Error saving FAISS index: {e}")
            raise
    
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
