#!/usr/bin/env python3
"""
Script to re-process all person images and rebuild FAISS index.
This script reads all person images, generates embeddings, and rebuilds the FAISS index.
"""

import asyncio
import sys
import os
import glob

# Add the project root to the Python path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from sqlalchemy.ext.asyncio import create_async_engine, AsyncSession
from sqlalchemy.orm import sessionmaker
from sqlalchemy import select, delete
import numpy as np
from app.core.config import settings
from app.models.person import Person, Embedding
from app.services.faiss_service import FAISSService
from app.services.face_service import face_service
import logging
import aiofiles

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


async def rebuild_all_embeddings():
    """Re-process all person images and rebuild FAISS index"""
    
    # Create database engine
    database_url = settings.database_url
    engine = create_async_engine(database_url, echo=False)
    async_session = sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)
    
    try:
        async with async_session() as session:
            # Delete old embeddings from database
            await session.execute(delete(Embedding))
            await session.commit()
            logger.info("Deleted old embeddings from database")
            
            # Delete old FAISS index file if it exists
            if os.path.exists(settings.faiss_index_path):
                os.remove(settings.faiss_index_path)
                logger.info(f"Deleted old FAISS index: {settings.faiss_index_path}")
            
            # Create new FAISS service instance
            faiss_service = FAISSService()
            
            # Get all persons from database
            result = await session.execute(select(Person).where(Person.is_active == True))
            persons = result.scalars().all()
            
            if not persons:
                logger.warning("No active persons found in database")
                return
            
            logger.info(f"Found {len(persons)} active persons in database")
            
            # Process each person
            for person in persons:
                logger.info(f"Processing person {person.id}: {person.last_name} {person.first_name}")
                
                # Get person's image directory
                person_dir = os.path.join(settings.storage_path, str(person.id))
                
                if not os.path.exists(person_dir):
                    logger.warning(f"No image directory found for person {person.id}")
                    continue
                
                # Get all image files
                image_files = glob.glob(os.path.join(person_dir, "*.jpg")) + \
                              glob.glob(os.path.join(person_dir, "*.jpeg")) + \
                              glob.glob(os.path.join(person_dir, "*.png"))
                
                if not image_files:
                    logger.warning(f"No images found for person {person.id}")
                    continue
                
                logger.info(f"Found {len(image_files)} images for person {person.id}")
                
                # Process each image
                embeddings = []
                for image_path in image_files:
                    try:
                        async with aiofiles.open(image_path, "rb") as f:
                            image_data = await f.read()
                        
                        embedding, success = face_service.process_image_for_registration(image_data)
                        
                        if success and embedding is not None:
                            embeddings.append(embedding)
                            logger.info(f"Successfully processed image: {image_path}")
                        else:
                            logger.warning(f"Failed to process image: {image_path}")
                    
                    except Exception as e:
                        logger.error(f"Error processing image {image_path}: {e}")
                
                if not embeddings:
                    logger.warning(f"No valid embeddings generated for person {person.id}")
                    continue
                
                # Average embeddings
                avg_embedding = face_service.average_embeddings(embeddings) if len(embeddings) > 1 else embeddings[0]
                
                # Add to FAISS with person_id mapping
                person_ids = [person.id]
                ids = faiss_service.add_vectors(avg_embedding.reshape(1, -1), person_ids)
                
                # Save to database
                for vector_id in ids:
                    embedding_record = Embedding(person_id=person.id, vector_id=vector_id)
                    session.add(embedding_record)
                
                await session.commit()
                logger.info(f"Added {len(ids)} embeddings for person {person.id}")
            
            logger.info("Successfully rebuilt all embeddings")
            logger.info(f"Total vectors in FAISS index: {faiss_service.get_vector_count()}")
    
    except Exception as e:
        logger.error(f"Error rebuilding embeddings: {e}")
        await session.rollback()
        raise
    finally:
        await engine.dispose()


if __name__ == "__main__":
    asyncio.run(rebuild_all_embeddings())
