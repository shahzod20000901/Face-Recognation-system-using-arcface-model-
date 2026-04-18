#!/usr/bin/env python3
"""
Batch Person Registration Script for 5M+ Persons
Optimized for large-scale registration using direct database and FAISS access.
This bypasses the HTTP API for much faster processing.
"""

import os
import sys
import time
import glob
import random
import asyncio
import logging
from pathlib import Path
from datetime import datetime, timedelta
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import List, Tuple, Optional
import numpy as np

# Add face_recognition_system to path
sys.path.insert(0, '/home/alfa/projects/INSIGHTFACE_ROOT/face_recognition_system')

from sqlalchemy.ext.asyncio import create_async_engine, AsyncSession
from sqlalchemy.orm import sessionmaker
from sqlalchemy import select, func

from app.core.config import settings
from app.models.person import Person, Department, Embedding
from app.services.face_service import FaceService
from app.services.faiss_service import FAISSService

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Configuration
IMAGES_DIR = "/home/alfa/projects/INSIGHTFACE_ROOT/train_database_faces/ms1m_112x112"
MAX_IMAGES_PER_PERSON = 5
BATCH_SIZE = 100  # Process 100 persons at a time
CHECKPOINT_FILE = "/tmp/batch_registration_checkpoint.txt"


class BatchRegistrationService:
    """Service for batch registering persons with direct database/FAISS access"""
    
    def __init__(self):
        self.face_service = FaceService()
        self.faiss_service = None  # Will be initialized in async context
        self.engine = None
        self.async_session = None
        self.processed_count = 0
        self.failed_count = 0
        self.start_time = None
    
    async def initialize(self):
        """Initialize database and FAISS connections"""
        logger.info("Initializing batch registration service...")
        
        # Database setup
        self.engine = create_async_engine(settings.database_url, echo=False)
        self.async_session = sessionmaker(self.engine, class_=AsyncSession, expire_on_commit=False)
        
        # FAISS setup
        self.faiss_service = FAISSService()
        
        self.start_time = time.time()
        logger.info("Initialization complete")
    
    def generate_jshshir(self) -> str:
        """Generate random 14-digit JSHSHIR"""
        return "".join([str(random.randint(0, 9)) for _ in range(14)])
    
    def generate_name(self) -> Tuple[str, str, str]:
        """Generate random name"""
        first_names = ["John", "Jane", "Michael", "Sarah", "David", "Emma", "James", "Emily",
                      "Robert", "Olivia", "William", "Sophia", "Richard", "Isabella", "Joseph", "Mia"]
        last_names = ["Smith", "Johnson", "Williams", "Brown", "Jones", "Garcia", "Miller", 
                     "Davis", "Rodriguez", "Martinez", "Hernandez", "Lopez", "Gonzalez", "Wilson"]
        middle_names = ["William", "James", "John", "Robert", "Michael", "David", "Richard", 
                       "Joseph", "Thomas", "Charles", "Edward", "Daniel", "Matthew", "Anthony"]
        return (
            random.choice(first_names),
            random.choice(last_names),
            random.choice(middle_names)
        )
    
    def generate_birth_date(self) -> str:
        """Generate random birth date"""
        start_date = datetime(1960, 1, 1)
        end_date = datetime(2005, 12, 31)
        delta = end_date - start_date
        random_days = random.randint(0, delta.days)
        birth_date = start_date + timedelta(days=random_days)
        return birth_date.strftime("%Y-%m-%d")
    
    def get_person_images(self, person_dir: Path) -> List[Path]:
        """Get images from person directory"""
        image_files = sorted(person_dir.glob("*.jpg"), key=lambda x: int(x.stem))
        return image_files[:MAX_IMAGES_PER_PERSON]
    
    def process_single_image(self, image_path: Path) -> Tuple[Optional[np.ndarray], bool]:
        """Process a single image and return embedding"""
        try:
            with open(image_path, 'rb') as f:
                image_data = f.read()
            
            embedding, success = self.face_service.process_image_for_registration(image_data)
            return embedding, success
        except Exception as e:
            logger.error(f"Error processing image {image_path}: {e}")
            return None, False
    
    async def register_single_person(self, person_dir_id: int, session: AsyncSession) -> bool:
        """Register a single person with all their images"""
        try:
            person_dir = Path(IMAGES_DIR) / str(person_dir_id)
            
            if not person_dir.exists():
                logger.warning(f"Directory not found: {person_dir}")
                return False
            
            images = self.get_person_images(person_dir)
            if not images:
                logger.warning(f"No images for person {person_dir_id}")
                return False
            
            # Generate embeddings
            embeddings = []
            for img_path in images:
                embedding, success = self.process_single_image(img_path)
                if success and embedding is not None:
                    embeddings.append(embedding)
            
            if not embeddings:
                logger.warning(f"No valid embeddings for person {person_dir_id}")
                return False
            
            # Average embeddings
            if len(embeddings) > 1:
                avg_embedding = self.face_service.average_embeddings(embeddings)
            else:
                avg_embedding = embeddings[0]
            
            # Create person in database
            first_name, last_name, middle_name = self.generate_name()
            
            person = Person(
                jshshir=self.generate_jshshir(),
                first_name=first_name,
                last_name=last_name,
                middle_name=middle_name,
                birth_date=self.generate_birth_date(),
                gender=random.choice(["M", "F"]),
                department_id=1,
                position="Employee",
                rank="Staff",
                is_active=True,
                image_count=len(embeddings)
            )
            
            session.add(person)
            await session.flush()  # Get person.id
            
            # Add to FAISS with person_id mapping
            person_ids = [person.id]
            vector_ids = self.faiss_service.add_vectors(
                avg_embedding.reshape(1, -1), 
                person_ids
            )
            
            # Save embedding metadata
            for vector_id in vector_ids:
                embedding_record = Embedding(
                    person_id=person.id,
                    vector_id=vector_id
                )
                session.add(embedding_record)
            
            await session.commit()
            
            self.processed_count += 1
            return True
            
        except Exception as e:
            logger.error(f"Error registering person {person_dir_id}: {e}")
            await session.rollback()
            self.failed_count += 1
            return False
    
    async def process_batch(self, person_ids: List[int]):
        """Process a batch of persons"""
        async with self.async_session() as session:
            for person_id in person_ids:
                success = await self.register_single_person(person_id, session)
                
                # Log progress every 10 persons
                if self.processed_count % 10 == 0:
                    elapsed = time.time() - self.start_time
                    rate = self.processed_count / elapsed if elapsed > 0 else 0
                    logger.info(f"Progress: {self.processed_count} persons, {rate:.1f} persons/sec")
    
    async def run_batch_registration(self, max_persons: Optional[int] = None):
        """Run batch registration for all persons"""
        logger.info("Starting batch registration...")
        
        # Get all person directories
        images_path = Path(IMAGES_DIR)
        person_dirs = [d for d in images_path.iterdir() if d.is_dir() and d.name.isdigit()]
        person_ids = sorted([int(d.name) for d in person_dirs])
        
        if max_persons:
            person_ids = person_ids[:max_persons]
        
        total_persons = len(person_ids)
        logger.info(f"Found {total_persons} persons to register")
        
        # Check for checkpoint
        start_idx = 0
        if os.path.exists(CHECKPOINT_FILE):
            with open(CHECKPOINT_FILE, 'r') as f:
                start_idx = int(f.read().strip())
            logger.info(f"Resuming from checkpoint: {start_idx}")
            person_ids = person_ids[start_idx:]
        
        # Process in batches
        for i in range(0, len(person_ids), BATCH_SIZE):
            batch = person_ids[i:i+BATCH_SIZE]
            logger.info(f"Processing batch {i//BATCH_SIZE + 1}/{(len(person_ids)-1)//BATCH_SIZE + 1} ({len(batch)} persons)")
            
            await self.process_batch(batch)
            
            # Save checkpoint
            with open(CHECKPOINT_FILE, 'w') as f:
                f.write(str(start_idx + i + len(batch)))
        
        # Final stats
        elapsed = time.time() - self.start_time
        logger.info("=" * 70)
        logger.info("BATCH REGISTRATION COMPLETE")
        logger.info("=" * 70)
        logger.info(f"Total processed: {self.processed_count}")
        logger.info(f"Failed: {self.failed_count}")
        logger.info(f"Total time: {elapsed:.1f} seconds")
        logger.info(f"Average rate: {self.processed_count/elapsed:.1f} persons/sec")
        logger.info(f"FAISS vectors: {self.faiss_service.get_vector_count()}")
        
        # Remove checkpoint file
        if os.path.exists(CHECKPOINT_FILE):
            os.remove(CHECKPOINT_FILE)
    
    async def cleanup(self):
        """Cleanup resources"""
        if self.engine:
            await self.engine.dispose()


async def main():
    """Main entry point"""
    service = BatchRegistrationService()
    
    try:
        await service.initialize()
        
        # For testing, limit to first 8 persons
        # Remove the limit for full 5M person processing
        await service.run_batch_registration(max_persons=8)
        
    except KeyboardInterrupt:
        logger.info("Interrupted by user. Progress saved to checkpoint.")
    except Exception as e:
        logger.error(f"Fatal error: {e}")
        raise
    finally:
        await service.cleanup()


if __name__ == "__main__":
    asyncio.run(main())
