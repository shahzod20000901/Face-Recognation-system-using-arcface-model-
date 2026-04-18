#!/usr/bin/env python3
"""Debug script to check embeddings and FAISS index"""

import asyncio
import sys
import os

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from app.db.database import get_db
from sqlalchemy import text
from app.services.faiss_service import FAISSService
import numpy as np

async def check_embeddings():
    """Check embeddings in database and FAISS index"""
    print("=" * 50)
    print("Embeddings Debug")
    print("=" * 50)
    
    # Check database
    async for db in get_db():
        result = await db.execute(text('SELECT COUNT(*) FROM embeddings'))
        db_count = result.scalar()
        print(f"\n1. Embeddings in database: {db_count}")
        
        result = await db.execute(text('SELECT COUNT(DISTINCT person_id) FROM embeddings'))
        person_count = result.scalar()
        print(f"2. Unique persons in database: {person_count}")
        
        result = await db.execute(text('SELECT id, person_id, vector_id FROM embeddings LIMIT 5'))
        rows = result.fetchall()
        print(f"\n3. Sample embeddings:")
        for row in rows:
            print(f"   ID: {row[0]}, Person ID: {row[1]}, Vector ID: {row[2]}")
        break
    
    # Check FAISS index
    print(f"\n4. Checking FAISS index...")
    faiss_service = FAISSService()
    print(f"   FAISS index total vectors: {faiss_service.current_id}")
    print(f"   FAISS index dimension: {faiss_service.dimension}")
    print(f"   FAISS index path: {faiss_service.index_path}")
    
    if faiss_service.index is not None:
        print(f"   FAISS index type: {type(faiss_service.index).__name__}")
    
    print("\n" + "=" * 50)

if __name__ == "__main__":
    asyncio.run(check_embeddings())
