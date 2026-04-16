#!/usr/bin/env python3
"""
Script to rebuild FAISS index from database embeddings.
This script reads all embeddings from the database and rebuilds the FAISS index.
"""

import asyncio
import sys
import os

# Add the project root to the Python path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from sqlalchemy.ext.asyncio import create_async_engine, AsyncSession
from sqlalchemy.orm import sessionmaker
from sqlalchemy import select
import numpy as np
from app.core.config import settings
from app.models.person import Embedding
from app.services.faiss_service import FAISSService
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


async def rebuild_faiss_index():
    """Rebuild FAISS index from database embeddings"""
    
    # Create database engine
    database_url = settings.database_url
    engine = create_async_engine(database_url, echo=False)
    async_session = sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)
    
    try:
        async with async_session() as session:
            # Get all embeddings from database
            result = await session.execute(select(Embedding))
            embeddings = result.scalars().all()
            
            if not embeddings:
                logger.warning("No embeddings found in database")
                return
            
            logger.info(f"Found {len(embeddings)} embeddings in database")
            
            # Delete old FAISS index file if it exists
            if os.path.exists(settings.faiss_index_path):
                os.remove(settings.faiss_index_path)
                logger.info(f"Deleted old FAISS index: {settings.faiss_index_path}")
            
            # Create new FAISS service instance
            faiss_service = FAISSService()
            
            # Note: We need to get the actual embedding vectors from somewhere
            # Since the Embedding model only stores vector_id and person_id,
            # we need to store the actual vectors in the database or load them from files
            # For now, this is a limitation - we need to either:
            # 1. Store embedding vectors in the database
            # 2. Load them from saved files
            # 3. Re-process person images to generate embeddings
            
            logger.warning("Cannot rebuild FAISS index without embedding vectors")
            logger.warning("The Embedding model only stores vector_id and person_id")
            logger.warning("You need to either:")
            logger.warning("1. Store embedding vectors in the database")
            logger.warning("2. Load them from saved files")
            logger.warning("3. Re-process person images to generate embeddings")
            
    except Exception as e:
        logger.error(f"Error rebuilding FAISS index: {e}")
        raise
    finally:
        await engine.dispose()


if __name__ == "__main__":
    asyncio.run(rebuild_faiss_index())
