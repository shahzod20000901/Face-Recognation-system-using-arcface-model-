"""
Scalable FAISS service for 10M+ embeddings with GPU acceleration
"""
import numpy as np
import faiss
import logging
import os
from typing import List, Tuple, Optional, Dict
from concurrent.futures import ThreadPoolExecutor
import redis
import pickle
from app.core.scalability_config import scalability_config

logger = logging.getLogger(__name__)

class ScalableFAISSService:
    """Scalable FAISS service with GPU support and hierarchical indexing"""
    
    def __init__(self):
        self.dimension = 512
        self.index_path = "./storage/models/scalable_faiss.index"
        self.metadata_path = "./storage/models/index_metadata.pkl"
        self.redis_client = redis.Redis(host='localhost', port=6379, db=0)
        
        # Multi-GPU setup
        self.gpu_indices = []
        self.shard_size = scalability_config.FAISS_SHARD_SIZE
        self.num_gpus = scalability_config.FAISS_NUM_GPUS
        
        # Hierarchical indices
        self.hierarchical_indices = {}
        self.current_id = 0
        
        self._initialize_gpu_indices()
        self._load_existing_index()
    
    def _initialize_gpu_indices(self):
        """Initialize GPU indices for sharding"""
        try:
            # Check available GPUs
            ngpus = faiss.get_num_gpus()
            logger.info(f"Available GPUs: {ngpus}")
            
            if ngpus == 0:
                logger.warning("No GPUs available, falling back to CPU")
                self.num_gpus = 0
                return
            
            # Use min(available_gpus, configured_gpus)
            self.num_gpus = min(ngpus, self.num_gpus)
            
            # Initialize GPU indices
            for i in range(self.num_gpus):
                try:
                    # Create HNSW index for each GPU
                    index = faiss.IndexHNSWFlat(self.dimension, scalability_config.FAISS_M)
                    index.hnsw.efConstruction = scalability_config.FAISS_EF_CONSTRUCTION
                    index.hnsw.efSearch = scalability_config.FAISS_EF_SEARCH
                    
                    # Move to GPU
                    gpu_index = faiss.index_cpu_to_gpu(faiss.StandardGpuResources(), i, index)
                    self.gpu_indices.append(gpu_index)
                    logger.info(f"GPU {i}: HNSW index initialized")
                except Exception as e:
                    logger.error(f"Failed to initialize GPU {i}: {e}")
                    
        except Exception as e:
            logger.error(f"GPU initialization failed: {e}")
            self.num_gpus = 0
    
    def _load_existing_index(self):
        """Load existing index from disk"""
        try:
            if os.path.exists(self.index_path) and os.path.exists(self.metadata_path):
                logger.info(f"Loading existing FAISS index from {self.index_path}")
                
                # Load metadata
                with open(self.metadata_path, 'rb') as f:
                    metadata = pickle.load(f)
                
                self.current_id = metadata.get('current_id', 0)
                
                # Load index
                if self.num_gpus > 0:
                    # Load to first GPU then distribute
                    cpu_index = faiss.read_index(self.index_path)
                    self.gpu_indices[0] = faiss.index_cpu_to_gpu(
                        faiss.StandardGpuResources(), 0, cpu_index
                    )
                    self._distribute_to_gpus()
                else:
                    self.gpu_indices = [faiss.read_index(self.index_path)]
                
                logger.info(f"Loaded index with {self.current_id} vectors")
            else:
                logger.info("Creating new FAISS index")
                self._create_new_index()
                
        except Exception as e:
            logger.error(f"Error loading FAISS index: {e}")
            self._create_new_index()
    
    def _create_new_index(self):
        """Create new FAISS index"""
        try:
            if self.num_gpus > 0:
                # Create HNSW index for each GPU
                for i in range(self.num_gpus):
                    index = faiss.IndexHNSWFlat(self.dimension, scalability_config.FAISS_M)
                    index.hnsw.efConstruction = scalability_config.FAISS_EF_CONSTRUCTION
                    index.hnsw.efSearch = scalability_config.FAISS_EF_SEARCH
                    
                    gpu_index = faiss.index_cpu_to_gpu(faiss.StandardGpuResources(), i, index)
                    self.gpu_indices.append(gpu_index)
            else:
                # CPU fallback
                index = faiss.IndexHNSWFlat(self.dimension, scalability_config.FAISS_M)
                index.hnsw.efConstruction = scalability_config.FAISS_EF_CONSTRUCTION
                index.hnsw.efSearch = scalability_config.FAISS_EF_SEARCH
                self.gpu_indices = [index]
                
            self.current_id = 0
            logger.info("Created new HNSW index")
            
        except Exception as e:
            logger.error(f"Error creating FAISS index: {e}")
            raise
    
    def _distribute_to_gpus(self):
        """Distribute index across multiple GPUs"""
        if self.num_gpus <= 1:
            return
            
        try:
            # Get total vectors
            total_vectors = self.gpu_indices[0].ntotal
            
            # Calculate vectors per GPU
            vectors_per_gpu = total_vectors // self.num_gpus
            
            # Extract vectors for each GPU
            for i in range(1, self.num_gpus):
                start_idx = i * vectors_per_gpu
                end_idx = min((i + 1) * vectors_per_gpu, total_vectors)
                
                if start_idx < end_idx:
                    # Extract vectors
                    vectors = self.gpu_indices[0].reconstruct_n(start_idx, end_idx - start_idx)
                    
                    # Create new index for this GPU
                    index = faiss.IndexHNSWFlat(self.dimension, scalability_config.FAISS_M)
                    index.hnsw.efConstruction = scalability_config.FAISS_EF_CONSTRUCTION
                    index.hnsw.efSearch = scalability_config.FAISS_EF_SEARCH
                    
                    gpu_index = faiss.index_cpu_to_gpu(faiss.StandardGpuResources(), i, index)
                    gpu_index.add(vectors)
                    self.gpu_indices[i] = gpu_index
            
            logger.info(f"Distributed {total_vectors} vectors across {self.num_gpus} GPUs")
            
        except Exception as e:
            logger.error(f"Error distributing to GPUs: {e}")
    
    def add_vectors(self, vectors: np.ndarray, metadata: Optional[Dict] = None) -> List[int]:
        """Add vectors to FAISS index with sharding"""
        try:
            # Ensure vectors are properly shaped
            vectors = vectors.astype('float32')
            if len(vectors.shape) == 1:
                vectors = vectors.reshape(1, -1)
            
            # Generate IDs for new vectors
            ids = list(range(self.current_id, self.current_id + len(vectors)))
            
            # Determine which GPU to use (round-robin)
            gpu_index = self.gpu_indices[self.current_id % self.num_gpus] if self.num_gpus > 0 else self.gpu_indices[0]
            
            # Add vectors to selected GPU
            gpu_index.add(vectors)
            self.current_id += len(vectors)
            
            # Cache hot embeddings in Redis
            if metadata:
                for i, vector_id in enumerate(ids):
                    cache_key = f"embedding:{vector_id}"
                    self.redis_client.setex(
                        cache_key, 
                        scalability_config.REDIS_QUERY_CACHE_TTL,
                        pickle.dumps(vectors[i])
                    )
            
            logger.info(f"Added {len(vectors)} vectors to GPU index")
            return ids
            
        except Exception as e:
            logger.error(f"Error adding vectors to FAISS: {e}")
            raise
    
    def search_similar(self, query_vector: np.ndarray, k: int = 10, 
                      filters: Optional[Dict] = None) -> Tuple[np.ndarray, List[int]]:
        """Search for similar vectors with hierarchical filtering"""
        try:
            # Check cache first
            cache_key = f"search:{hash(query_vector.tobytes())}:{k}"
            cached_result = self.redis_client.get(cache_key)
            if cached_result:
                result = pickle.loads(cached_result)
                return result
            
            # Ensure query vector is properly shaped
            query_vector = query_vector.astype('float32').reshape(1, -1)
            
            # Search across all GPUs in parallel
            all_distances = []
            all_indices = []
            
            def search_gpu(gpu_index, offset):
                try:
                    distances, indices = gpu_index.search(query_vector, k)
                    # Add offset to indices
                    indices[0] += offset
                    return distances[0], indices[0]
                except Exception as e:
                    logger.error(f"GPU search failed: {e}")
                    return np.array([]), np.array([])
            
            # Calculate offsets for each GPU
            with ThreadPoolExecutor(max_workers=self.num_gpus) as executor:
                futures = []
                offset = 0
                
                for i, gpu_index in enumerate(self.gpu_indices):
                    future = executor.submit(search_gpu, gpu_index, offset)
                    futures.append(future)
                    offset += gpu_index.ntotal
                
                # Collect results
                for future in futures:
                    distances, indices = future.result()
                    if len(distances) > 0:
                        all_distances.extend(distances)
                        all_indices.extend(indices)
            
            # Combine and sort results
            if all_distances:
                combined = list(zip(all_distances, all_indices))
                combined.sort(key=lambda x: x[0])  # Sort by distance
                
                # Take top k results
                final_distances = np.array([d for d, _ in combined[:k]])
                final_indices = [i for _, i in combined[:k]]
                
                # Cache result
                result = (final_distances, final_indices)
                self.redis_client.setex(
                    cache_key,
                    scalability_config.REDIS_QUERY_CACHE_TTL,
                    pickle.dumps(result)
                )
                
                return result
            else:
                return np.array([]), []
                
        except Exception as e:
            logger.error(f"Error searching FAISS: {e}")
            return np.array([]), []
    
    def save_index(self):
        """Save index to disk"""
        try:
            # Save all GPU indices to CPU first
            if self.num_gpus > 0:
                cpu_index = faiss.IndexHNSWFlat(self.dimension, scalability_config.FAISS_M)
                
                # Combine all GPU indices
                for gpu_index in self.gpu_indices:
                    cpu_index_part = faiss.index_gpu_to_cpu(gpu_index)
                    vectors = cpu_index_part.reconstruct_n(0, cpu_index_part.ntotal)
                    cpu_index.add(vectors)
                
                faiss.write_index(cpu_index, self.index_path)
            else:
                faiss.write_index(self.gpu_indices[0], self.index_path)
            
            # Save metadata
            metadata = {
                'current_id': self.current_id,
                'num_gpus': self.num_gpus,
                'config': scalability_config.get_index_config()
            }
            
            with open(self.metadata_path, 'wb') as f:
                pickle.dump(metadata, f)
            
            logger.info(f"Saved FAISS index with {self.current_id} vectors")
            
        except Exception as e:
            logger.error(f"Error saving FAISS index: {e}")
    
    def get_stats(self) -> Dict:
        """Get index statistics"""
        try:
            total_vectors = sum(index.ntotal for index in self.gpu_indices)
            
            return {
                'total_vectors': total_vectors,
                'current_id': self.current_id,
                'num_gpus': self.num_gpus,
                'shard_size': self.shard_size,
                'index_type': scalability_config.FAISS_INDEX_TYPE,
                'dimension': self.dimension
            }
        except Exception as e:
            logger.error(f"Error getting stats: {e}")
            return {}

# Global scalable FAISS service instance
scalable_faiss_service = ScalableFAISSService()
