"""
Hierarchical search service for 10M+ persons with multi-level filtering
"""
import numpy as np
import logging
from typing import List, Tuple, Optional, Dict, Any
from sqlalchemy.orm import Session
from app.models.person import Person
from app.models.embedding import Embedding
from app.core.scalability_config import scalability_config
from app.services.scalable_faiss_service import scalable_faiss_service
import redis
import pickle

logger = logging.getLogger(__name__)

class HierarchicalSearchService:
    """Hierarchical search service for large-scale face recognition"""
    
    def __init__(self):
        self.redis_client = redis.Redis(host='localhost', port=6379, db=1)
        self.age_groups = scalability_config.AGE_GROUPS
        self.filters = scalability_config.get_hierarchical_filters()
    
    def search_persons(self, query_embedding: np.ndarray, 
                       db: Session, 
                       k: int = 10,
                       demographic_filters: Optional[Dict] = None) -> List[Dict]:
        """
        Search for persons using hierarchical filtering
        
        Args:
            query_embedding: Face embedding to search for
            db: Database session
            k: Number of results to return
            demographic_filters: Dict with age, gender, department, etc.
        
        Returns:
            List of matching persons with similarity scores
        """
        try:
            # Level 1: Demographic filtering
            candidate_persons = self._apply_demographic_filters(db, demographic_filters)
            
            if not candidate_persons:
                logger.info("No candidates found after demographic filtering")
                return []
            
            # Level 2: Get candidate embeddings
            candidate_embeddings = self._get_candidate_embeddings(candidate_persons)
            
            if not candidate_embeddings:
                logger.info("No embeddings found for candidates")
                return []
            
            # Level 3: FAISS similarity search
            similar_embedding_ids = self._search_similar_embeddings(
                query_embedding, candidate_embeddings, k * 3  # Get more candidates
            )
            
            # Level 4: Get final persons with similarity scores
            results = self._get_final_results(db, similar_embedding_ids, k)
            
            # Cache results
            cache_key = f"search:{hash(query_embedding.tobytes())}:{k}:{hash(str(demographic_filters))}"
            self.redis_client.setex(
                cache_key,
                scalability_config.REDIS_QUERY_CACHE_TTL,
                pickle.dumps(results)
            )
            
            return results
            
        except Exception as e:
            logger.error(f"Error in hierarchical search: {e}")
            return []
    
    def _apply_demographic_filters(self, db: Session, filters: Optional[Dict]) -> List[Person]:
        """Apply Level 1 demographic filtering"""
        try:
            query = db.query(Person).filter(Person.is_active == True)
            
            if not filters:
                # If no filters, limit to reasonable number for performance
                return query.limit(100000).all()
            
            # Apply age filter
            if 'age' in filters:
                age = filters['age']
                for start_age, end_age in self.age_groups:
                    if start_age <= age <= end_age:
                        # Calculate birth year range
                        current_year = 2026
                        birth_year_start = current_year - end_age
                        birth_year_end = current_year - start_age
                        
                        query = query.filter(
                            Person.birth_date >= f"{birth_year_start}-01-01",
                            Person.birth_date <= f"{birth_year_end}-12-31"
                        )
                        break
            
            # Apply gender filter
            if 'gender' in filters:
                query = query.filter(Person.gender == filters['gender'])
            
            # Apply department filter
            if 'department_id' in filters:
                query = query.filter(Person.department_id == filters['department_id'])
            
            # Apply region filter (if available)
            if 'region_id' in filters and hasattr(Person, 'region_id'):
                query = query.filter(Person.region_id == filters['region_id'])
            
            # Limit results for performance
            candidates = query.limit(100000).all()
            logger.info(f"Demographic filtering: {len(candidates)} candidates")
            
            return candidates
            
        except Exception as e:
            logger.error(f"Error applying demographic filters: {e}")
            return []
    
    def _get_candidate_embeddings(self, persons: List[Person]) -> List[Tuple[int, np.ndarray]]:
        """Get embeddings for candidate persons"""
        try:
            candidate_data = []
            
            for person in persons:
                # Check cache first
                cache_key = f"person_embedding:{person.id}"
                cached_embedding = self.redis_client.get(cache_key)
                
                if cached_embedding:
                    embedding_data = pickle.loads(cached_embedding)
                    candidate_data.append((person.id, embedding_data))
                else:
                    # Get from database
                    embedding = self._get_person_embedding_from_db(person.id)
                    if embedding is not None:
                        candidate_data.append((person.id, embedding))
                        # Cache the embedding
                        self.redis_client.setex(
                            cache_key,
                            scalability_config.REDIS_HOT_EMBEDDINGS,
                            pickle.dumps(embedding)
                        )
            
            logger.info(f"Retrieved {len(candidate_data)} candidate embeddings")
            return candidate_data
            
        except Exception as e:
            logger.error(f"Error getting candidate embeddings: {e}")
            return []
    
    def _get_person_embedding_from_db(self, person_id: int) -> Optional[np.ndarray]:
        """Get person embedding from database (placeholder)"""
        # This would typically query the database
        # For now, return None to use FAISS
        return None
    
    def _search_similar_embeddings(self, query_embedding: np.ndarray, 
                                 candidate_embeddings: List[Tuple[int, np.ndarray]], 
                                 k: int) -> List[Tuple[int, float]]:
        """Search for similar embeddings using FAISS"""
        try:
            # Use FAISS for similarity search
            distances, indices = scalable_faiss_service.search_similar(query_embedding, k)
            
            results = []
            for i, (distance, idx) in enumerate(zip(distances, indices)):
                if idx >= 0 and i < len(candidate_embeddings):
                    person_id, _ = candidate_embeddings[idx]
                    similarity_score = 1.0 / (1.0 + distance)  # Convert distance to similarity
                    results.append((person_id, similarity_score))
            
            logger.info(f"FAISS search: {len(results)} similar embeddings found")
            return results
            
        except Exception as e:
            logger.error(f"Error in FAISS search: {e}")
            return []
    
    def _get_final_results(self, db: Session, 
                          similar_embedding_ids: List[Tuple[int, float]], 
                          k: int) -> List[Dict]:
        """Get final person results with similarity scores"""
        try:
            # Sort by similarity score
            similar_embedding_ids.sort(key=lambda x: x[1], reverse=True)
            
            results = []
            for person_id, similarity_score in similar_embedding_ids[:k]:
                person = db.query(Person).filter(Person.id == person_id).first()
                if person:
                    result = {
                        'person_id': person.id,
                        'jshshir': person.jshshir,
                        'first_name': person.first_name,
                        'last_name': person.last_name,
                        'middle_name': person.middle_name,
                        'birth_date': person.birth_date,
                        'gender': person.gender,
                        'department_id': person.department_id,
                        'position': person.position,
                        'rank': person.rank,
                        'similarity_score': similarity_score,
                        'image_count': person.image_count
                    }
                    results.append(result)
            
            logger.info(f"Final results: {len(results)} persons")
            return results
            
        except Exception as e:
            logger.error(f"Error getting final results: {e}")
            return []
    
    def batch_search(self, query_embeddings: List[np.ndarray], 
                    db: Session, 
                    k: int = 10,
                    demographic_filters: Optional[Dict] = None) -> List[List[Dict]]:
        """Batch search for multiple query embeddings"""
        try:
            all_results = []
            
            for query_embedding in query_embeddings:
                results = self.search_persons(
                    query_embedding, db, k, demographic_filters
                )
                all_results.append(results)
            
            return all_results
            
        except Exception as e:
            logger.error(f"Error in batch search: {e}")
            return []
    
    def get_search_stats(self) -> Dict:
        """Get search service statistics"""
        try:
            faiss_stats = scalable_faiss_service.get_stats()
            
            return {
                'faiss_stats': faiss_stats,
                'cache_size': self.redis_client.dbsize(),
                'age_groups': len(self.age_groups),
                'available_filters': self.filters
            }
        except Exception as e:
            logger.error(f"Error getting search stats: {e}")
            return {}

# Global hierarchical search service instance
hierarchical_search_service = HierarchicalSearchService()
