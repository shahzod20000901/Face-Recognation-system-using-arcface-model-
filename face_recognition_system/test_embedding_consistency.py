#!/usr/bin/env python3
"""Test embedding consistency between training and recognition"""

import asyncio
import sys
import os
import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from app.db.database import get_db
from sqlalchemy import text
from app.services.face_service import FaceService
from app.services.faiss_service import FAISSService

async def test_consistency():
    """Test if embeddings from training match embeddings from recognition"""
    print("=" * 50)
    print("Embedding Consistency Test")
    print("=" * 50)
    
    # Get a person with images
    async for db in get_db():
        result = await db.execute(text('''
            SELECT p.id, p.first_name, p.last_name, p.primary_image
            FROM persons p
            WHERE p.primary_image IS NOT NULL
            LIMIT 1
        '''))
        row = result.fetchone()
        
        if not row:
            print("No person with primary image found")
            break
        
        person_id = row[0]
        name = f"{row[1]} {row[2]}"
        primary_image_path = row[3]
        
        print(f"\nTesting person: {name} (ID: {person_id})")
        print(f"Primary image: {primary_image_path}")
        
        # Get stored embedding from FAISS
        result = await db.execute(text('''
            SELECT e.vector_id
            FROM embeddings e
            WHERE e.person_id = :person_id
            LIMIT 1
        '''), {'person_id': person_id})
        row = result.fetchone()
        
        if not row:
            print("No embedding found for this person")
            break
        
        vector_id = row[0]
        print(f"Stored vector ID: {vector_id}")
        
        # Get the stored embedding from FAISS
        faiss_service = FAISSService()
        stored_embedding = np.zeros((1, faiss_service.dimension), dtype='float32')
        faiss_service.index.reconstruct(int(vector_id), stored_embedding[0])
        stored_embedding = stored_embedding[0]
        stored_embedding = stored_embedding / np.linalg.norm(stored_embedding)
        
        print(f"Stored embedding shape: {stored_embedding.shape}")
        print(f"Stored embedding norm: {np.linalg.norm(stored_embedding):.4f}")
        
        # Get fresh embedding from the same image
        face_service = FaceService()
        
        # Read the image
        full_image_path = os.path.join('/home/alfa/projects/INSIGHTFACE_ROOT/face_recognition_system/storage/faces', str(person_id), primary_image_path)
        print(f"\nReading image from: {full_image_path}")
        
        if not os.path.exists(full_image_path):
            print(f"Image not found: {full_image_path}")
            break
        
        with open(full_image_path, 'rb') as f:
            image_data = f.read()
        
        # Extract fresh embedding
        fresh_embedding, success = face_service.process_image_for_recognition(image_data)
        
        if not success or fresh_embedding is None:
            print("Failed to extract fresh embedding")
            break
        
        fresh_embedding = fresh_embedding.flatten()
        fresh_embedding = fresh_embedding / np.linalg.norm(fresh_embedding)
        
        print(f"Fresh embedding shape: {fresh_embedding.shape}")
        print(f"Fresh embedding norm: {np.linalg.norm(fresh_embedding):.4f}")
        
        # Calculate similarity
        similarity = np.dot(stored_embedding, fresh_embedding)
        print(f"\nSimilarity between stored and fresh: {similarity:.4f}")
        
        if similarity > 0.9:
            print("✓ Embeddings are consistent (similarity > 0.9)")
        elif similarity > 0.7:
            print("⚠ Embeddings are somewhat consistent (similarity > 0.7)")
        else:
            print("✗ Embeddings are NOT consistent (similarity < 0.7)")
            print("This indicates a preprocessing or model issue")
        
        break
    
    print("\n" + "=" * 50)

if __name__ == "__main__":
    asyncio.run(test_consistency())
