"""
Multi-image embedding service for 100M+ images with advanced averaging strategies
"""
import numpy as np
import logging
from typing import List, Tuple, Optional, Dict, Any
from concurrent.futures import ThreadPoolExecutor, as_completed
import cv2
import insightface
from app.core.scalability_config import scalability_config
from app.services.face_service import FaceService
from app.services.scalable_faiss_service import scalable_faiss_service
import redis
import pickle

logger = logging.getLogger(__name__)

class MultiImageEmbeddingService:
    """Advanced multi-image embedding service for large-scale processing"""
    
    def __init__(self):
        self.face_service = FaceService()
        self.redis_client = redis.Redis(host='localhost', port=6379, db=2)
        self.max_images_per_person = scalability_config.MAX_IMAGES_PER_PERSON
        self.averaging_strategy = scalability_config.EMBEDDING_AVERAGING_STRATEGY
        self.batch_size = scalability_config.BATCH_SIZE
        self.parallel_workers = scalability_config.PARALLEL_WORKERS
    
    def process_person_images(self, person_id: int, image_paths: List[str]) -> Optional[np.ndarray]:
        """
        Process multiple images for a person with advanced averaging
        
        Args:
            person_id: Person ID
            image_paths: List of image file paths
            
        Returns:
            Averaged embedding or None if failed
        """
        try:
            # Limit number of images per person
            if len(image_paths) > self.max_images_per_person:
                image_paths = image_paths[:self.max_images_per_person]
                logger.warning(f"Limited to {self.max_images_per_person} images for person {person_id}")
            
            # Process images in parallel
            embeddings = self._process_images_parallel(image_paths)
            
            if not embeddings:
                logger.error(f"No valid embeddings found for person {person_id}")
                return None
            
            # Apply advanced averaging strategy
            averaged_embedding = self._advanced_average_embeddings(embeddings, image_paths)
            
            # Cache the result
            cache_key = f"person_avg_embedding:{person_id}"
            self.redis_client.setex(
                cache_key,
                3600,  # 1 hour cache
                pickle.dumps(averaged_embedding)
            )
            
            logger.info(f"Processed {len(embeddings)} images for person {person_id}")
            return averaged_embedding
            
        except Exception as e:
            logger.error(f"Error processing person images: {e}")
            return None
    
    def _process_images_parallel(self, image_paths: List[str]) -> List[Tuple[np.ndarray, float]]:
        """Process images in parallel with quality scoring"""
        try:
            embeddings_with_scores = []
            
            # Process in batches to avoid memory issues
            for i in range(0, len(image_paths), self.batch_size):
                batch_paths = image_paths[i:i + self.batch_size]
                
                with ThreadPoolExecutor(max_workers=self.parallel_workers) as executor:
                    # Submit all tasks
                    future_to_path = {
                        executor.submit(self._process_single_image, path): path 
                        for path in batch_paths
                    }
                    
                    # Collect results
                    for future in as_completed(future_to_path):
                        path = future_to_path[future]
                        try:
                            embedding, quality_score = future.result()
                            if embedding is not None and quality_score > 0.3:  # Quality threshold
                                embeddings_with_scores.append((embedding, quality_score))
                        except Exception as e:
                            logger.warning(f"Failed to process image {path}: {e}")
            
            logger.info(f"Successfully processed {len(embeddings_with_scores)}/{len(image_paths)} images")
            return embeddings_with_scores
            
        except Exception as e:
            logger.error(f"Error in parallel processing: {e}")
            return []
    
    def _process_single_image(self, image_path: str) -> Tuple[Optional[np.ndarray], float]:
        """Process single image and return embedding with quality score"""
        try:
            # Read image
            image = cv2.imread(image_path)
            if image is None:
                return None, 0.0
            
            # Validate image
            image_data = cv2.imencode('.jpg', image)[1].tobytes()
            is_valid, message = self.face_service.validate_image(image_data)
            
            if not is_valid:
                logger.debug(f"Image validation failed: {message}")
                return None, 0.0
            
            # Extract embedding
            embedding, success = self.face_service.process_image_for_registration(image_data)
            
            if not success or embedding is None:
                return None, 0.0
            
            # Calculate quality score
            quality_score = self._calculate_image_quality(image, embedding)
            
            return embedding, quality_score
            
        except Exception as e:
            logger.error(f"Error processing single image: {e}")
            return None, 0.0
    
    def _calculate_image_quality(self, image: np.ndarray, embedding: np.ndarray) -> float:
        """Calculate image quality score"""
        try:
            quality_score = 0.0
            
            # Factor 1: Image resolution
            height, width = image.shape[:2]
            resolution_score = min(1.0, (height * width) / (1000 * 1000))  # 1MP = 1.0
            quality_score += resolution_score * 0.3
            
            # Factor 2: Face detection confidence
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
            faces = face_cascade.detectMultiScale(gray, 1.1, 5)
            
            if len(faces) > 0:
                # Face size score
                x, y, w, h = faces[0]
                face_area = w * h
                face_score = min(1.0, face_area / (200 * 200))  # 200x200 = 1.0
                quality_score += face_score * 0.4
                
                # Face position score (center is better)
                center_x, center_y = width // 2, height // 2
                face_center_x = x + w // 2
                face_center_y = y + h // 2
                
                distance_from_center = np.sqrt((face_center_x - center_x)**2 + (face_center_y - center_y)**2)
                max_distance = np.sqrt(center_x**2 + center_y**2)
                position_score = 1.0 - (distance_from_center / max_distance)
                quality_score += position_score * 0.2
            else:
                quality_score += 0.0  # No face detected
            
            # Factor 3: Embedding magnitude (quality indicator)
            embedding_magnitude = np.linalg.norm(embedding)
            magnitude_score = min(1.0, embedding_magnitude / 10.0)  # Normalize
            quality_score += magnitude_score * 0.1
            
            return min(1.0, quality_score)
            
        except Exception as e:
            logger.error(f"Error calculating quality: {e}")
            return 0.0
    
    def _advanced_average_embeddings(self, embeddings_with_scores: List[Tuple[np.ndarray, float]], 
                                   image_paths: List[str]) -> np.ndarray:
        """Advanced embedding averaging with quality weighting"""
        try:
            if not embeddings_with_scores:
                raise ValueError("No embeddings provided")
            
            if len(embeddings_with_scores) == 1:
                return embeddings_with_scores[0][0]
            
            # Extract embeddings and scores
            embeddings = [emb for emb, _ in embeddings_with_scores]
            scores = [score for _, score in embeddings_with_scores]
            
            # Normalize scores
            total_score = sum(scores)
            if total_score == 0:
                weights = np.ones(len(scores)) / len(scores)
            else:
                weights = np.array(scores) / total_score
            
            if self.averaging_strategy == "weighted":
                # Weighted averaging based on quality
                stacked_embeddings = np.stack(embeddings)
                avg_embedding = np.average(stacked_embeddings, axis=0, weights=weights)
                
            elif self.averaging_strategy == "median":
                # Median embedding (more robust to outliers)
                stacked_embeddings = np.stack(embeddings)
                avg_embedding = np.median(stacked_embeddings, axis=0)
                
            elif self.averaging_strategy == "quality_threshold":
                # Use only high-quality embeddings
                threshold = np.percentile(scores, 25)  # Use top 75%
                high_quality_indices = [i for i, score in enumerate(scores) if score >= threshold]
                
                if len(high_quality_indices) >= 2:
                    high_quality_embeddings = [embeddings[i] for i in high_quality_indices]
                    stacked_embeddings = np.stack(high_quality_embeddings)
                    avg_embedding = np.mean(stacked_embeddings, axis=0)
                else:
                    # Fallback to simple average
                    stacked_embeddings = np.stack(embeddings)
                    avg_embedding = np.mean(stacked_embeddings, axis=0)
            else:
                # Simple averaging (default)
                stacked_embeddings = np.stack(embeddings)
                avg_embedding = np.mean(stacked_embeddings, axis=0)
            
            # Normalize the averaged embedding
            avg_embedding = avg_embedding / np.linalg.norm(avg_embedding)
            
            logger.info(f"Averaged {len(embeddings)} embeddings using {self.averaging_strategy} strategy")
            return avg_embedding
            
        except Exception as e:
            logger.error(f"Error averaging embeddings: {e}")
            raise
    
    def batch_process_persons(self, person_data: List[Tuple[int, List[str]]]) -> Dict[int, np.ndarray]:
        """Batch process multiple persons"""
        try:
            results = {}
            
            with ThreadPoolExecutor(max_workers=self.parallel_workers // 2) as executor:
                # Submit all tasks
                future_to_person = {
                    executor.submit(self.process_person_images, person_id, image_paths): person_id
                    for person_id, image_paths in person_data
                }
                
                # Collect results
                for future in as_completed(future_to_person):
                    person_id = future_to_person[future]
                    try:
                        embedding = future.result()
                        if embedding is not None:
                            results[person_id] = embedding
                    except Exception as e:
                        logger.error(f"Failed to process person {person_id}: {e}")
            
            logger.info(f"Batch processed {len(results)}/{len(person_data)} persons")
            return results
            
        except Exception as e:
            logger.error(f"Error in batch processing: {e}")
            return {}
    
    def get_embedding_stats(self) -> Dict:
        """Get embedding service statistics"""
        try:
            return {
                'max_images_per_person': self.max_images_per_person,
                'averaging_strategy': self.averaging_strategy,
                'batch_size': self.batch_size,
                'parallel_workers': self.parallel_workers,
                'cache_size': self.redis_client.dbsize()
            }
        except Exception as e:
            logger.error(f"Error getting stats: {e}")
            return {}

# Global multi-image embedding service instance
multi_image_embedding_service = MultiImageEmbeddingService()
