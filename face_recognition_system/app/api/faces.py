from fastapi import APIRouter, HTTPException, status, Depends, UploadFile, File, Form
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select, and_, func
from typing import List, Optional
from pydantic import BaseModel
import os
import uuid
import aiofiles
import numpy as np
import logging

from app.db.database import get_db
from app.models.person import Person, Department, Embedding
from app.core.auth import get_current_user
from app.core.config import settings
from app.services.face_service import face_service
from app.services.faiss_service import faiss_service

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/faces", tags=["faces"])


class FaceRegistrationRequest(BaseModel):
    person_id: int


class RecognitionResponse(BaseModel):
    recognized: bool
    person_id: Optional[int] = None
    full_name: Optional[str] = None
    similarity: Optional[float] = None
    confidence: Optional[float] = None
    primary_image_base64: Optional[str] = None
    message: str = "Shaxs aniqlanmadi"


class RegistrationResponse(BaseModel):
    message: str
    embeddings_added: int
    total_embeddings: int


@router.post("/register", response_model=RegistrationResponse)
async def register_face(
    person_id: int = Form(...),
    images: List[UploadFile] = File(...),
    db: AsyncSession = Depends(get_db),
    current_user: dict = Depends(get_current_user)
):
    """Register face images for a person"""
    # Check if person exists
    result = await db.execute(select(Person).where(Person.id == person_id))
    person = result.scalar_one_or_none()
    
    if not person:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Person not found"
        )
    
    # Check current embedding count
    embeddings_result = await db.execute(
        select(func.count(Embedding.id)).where(Embedding.person_id == person_id)
    )
    current_embeddings = embeddings_result.scalar() or 0
    
    # Check if we already have enough embeddings for this person
    if current_embeddings >= settings.embeddings_per_person:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Person already has maximum {settings.embeddings_per_person} embeddings"
        )
    
    # Process images
    valid_embeddings = []
    max_new_embeddings = settings.embeddings_per_person - current_embeddings
    
    for i, image in enumerate(images):
        if i >= max_new_embeddings:
            break
            
        # Validate image
        if not image.content_type.startswith('image/'):
            continue
        
        # Read image data
        image_data = await image.read()
        
        # Validate image with face detection
        is_valid, message = face_service.validate_image(image_data)
        if not is_valid:
            continue
        
        # Process image for embedding
        embedding, success = face_service.process_image_for_registration(image_data)
        if success and embedding is not None:
            valid_embeddings.append(embedding)
    
    if not valid_embeddings:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="No valid face images found"
        )
    
    # Add embeddings to FAISS with person_id mapping
    embedding_array = np.array(valid_embeddings)
    person_ids = [person_id] * len(valid_embeddings)
    vector_ids = faiss_service.add_vectors(embedding_array, person_ids)
    
    # Save embedding metadata to database
    embeddings_added = 0
    for vector_id in vector_ids:
        db_embedding = Embedding(
            person_id=person_id,
            vector_id=vector_id
        )
        db.add(db_embedding)
        embeddings_added += 1
    
    await db.commit()
    
    # Update total embeddings count
    total_embeddings = current_embeddings + embeddings_added
    
    return RegistrationResponse(
        message=f"Successfully registered {embeddings_added} face embeddings",
        embeddings_added=embeddings_added,
        total_embeddings=total_embeddings
    )


@router.post("/recognize", response_model=RecognitionResponse)
async def recognize_face(
    image: UploadFile = File(...),
    threshold: Optional[float] = Form(settings.similarity_threshold),
    db: AsyncSession = Depends(get_db),
    current_user: dict = Depends(get_current_user)
):
    """Recognize face from uploaded image"""
    logger.info(f"Recognition request received. Image filename: {image.filename}, Content-Type: {image.content_type}")
    
    # Validate image
    if not image.content_type.startswith('image/'):
        logger.error(f"Invalid image content type: {image.content_type}")
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="File must be an image"
        )
    
    # Read image data
    image_data = await image.read()
    logger.info(f"Image data size: {len(image_data)} bytes")
    
    # Validate image size
    if len(image_data) > 750 * 1024:
        logger.error(f"Image size exceeds limit: {len(image_data)} bytes")
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Image size exceeds 750 KB limit"
        )
    
    # Process image for recognition
    logger.info("Processing image for recognition...")
    embedding, success = face_service.process_image_for_recognition(image_data)
    logger.info(f"Face detection result: success={success}, embedding is None={embedding is None}")
    
    if not success or embedding is None:
        logger.warning("Face not detected in image")
        return RecognitionResponse(
            recognized=False,
            message="Yuz aniqlanmadi"
        )
    
    # Search in FAISS
    try:
        similarities, indices = faiss_service.search_similar(embedding, k=3)
        logger.info(f"FAISS search results: similarities={similarities}, indices={indices}, threshold={threshold}")
        
        # Find best match above threshold
        best_similarity = 0
        best_person_id = None
        
        for similarity, vector_id in zip(similarities, indices):
            logger.info(f"Checking match: similarity={similarity}, vector_id={vector_id}, threshold={threshold}")
            if similarity > threshold and similarity > best_similarity:
                # Find person by vector_id
                result = await db.execute(
                    select(Embedding.person_id).where(Embedding.vector_id == int(vector_id))
                )
                person_id = result.scalar_one_or_none()
                logger.info(f"Person ID for vector_id {vector_id}: {person_id}")
                
                if person_id:
                    best_similarity = similarity
                    best_person_id = person_id
        
        logger.info(f"Best match: person_id={best_person_id}, similarity={best_similarity}")
        
        if best_person_id:
            # Get person details
            result = await db.execute(
                select(Person, Department.name)
                .join(Department)
                .where(Person.id == best_person_id)
            )
            row = result.first()
            
            if row:
                person, dept_name = row
                full_name = f"{person.last_name} {person.first_name} {person.middle_name}"
                
                # Read primary image and convert to base64
                primary_image_base64 = None
                if person.primary_image:
                    person_dir = os.path.join(settings.storage_path, str(person.id))
                    primary_image_path = os.path.join(person_dir, person.primary_image)
                    if os.path.exists(primary_image_path):
                        async with aiofiles.open(primary_image_path, "rb") as f:
                            image_data = await f.read()
                            import base64
                            primary_image_base64 = base64.b64encode(image_data).decode('utf-8')
                
                return RecognitionResponse(
                    recognized=True,
                    person_id=person.id,
                    full_name=full_name,
                    similarity=float(best_similarity),
                    confidence=float(best_similarity),
                    primary_image_base64=primary_image_base64,
                    message="Shaxs muvaffaqiyatli aniqlandi"
                )
        
        return RecognitionResponse(
            recognized=False,
            similarity=float(similarities[0]) if len(similarities) > 0 else 0.0,
            message="Shaxs aniqlanmadi"
        )
        
    except Exception as e:
        return RecognitionResponse(
            recognized=False,
            message=f"Xatolik yuz berdi: {str(e)}"
        )


@router.post("/recognize-batch")
async def recognize_faces_batch(
    images: List[UploadFile] = File(...),
    threshold: Optional[float] = Form(settings.similarity_threshold),
    db: AsyncSession = Depends(get_db),
    current_user: dict = Depends(get_current_user)
):
    """Recognize faces from multiple images"""
    results = []
    
    for image in images:
        # Validate image
        if not image.content_type.startswith('image/'):
            results.append({
                "filename": image.filename,
                "recognized": False,
                "message": "Invalid image format"
            })
            continue
        
        try:
            # Read image data
            image_data = await image.read()
            
            # Process image for recognition
            embedding, success = face_service.process_image_for_recognition(image_data)
            
            if not success or embedding is None:
                results.append({
                    "filename": image.filename,
                    "recognized": False,
                    "message": "Yuz aniqlanmadi"
                })
                continue
            
            # Search in FAISS
            similarities, indices = faiss_service.search_similar(embedding, k=3)
            
            # Find best match above threshold
            best_similarity = 0
            best_person_id = None
            
            for similarity, vector_id in zip(similarities, indices):
                if similarity > threshold and similarity > best_similarity:
                    # Find person by vector_id
                    result = await db.execute(
                        select(Embedding.person_id).where(Embedding.vector_id == int(vector_id))
                    )
                    person_id = result.scalar_one_or_none()
                    
                    if person_id:
                        best_similarity = similarity
                        best_person_id = person_id
            
            if best_person_id:
                # Get person details
                result = await db.execute(
                    select(Person, Department.name)
                    .join(Department)
                    .where(Person.id == best_person_id)
                )
                row = result.first()
                
                if row:
                    person, dept_name = row
                    full_name = f"{person.last_name} {person.first_name} {person.middle_name}"
                    
                    results.append({
                        "filename": image.filename,
                        "recognized": True,
                        "person_id": person.id,
                        "full_name": full_name,
                        "similarity": float(best_similarity),
                        "message": "Shaxs muvaffaqiyatli aniqlandi"
                    })
                else:
                    results.append({
                        "filename": image.filename,
                        "recognized": False,
                        "message": "Shaxs ma'lumotlari topilmadi"
                    })
            else:
                results.append({
                    "filename": image.filename,
                    "recognized": False,
                    "similarity": float(similarities[0]) if len(similarities) > 0 else 0.0,
                    "message": "Shaxs aniqlanmadi"
                })
                
        except Exception as e:
            results.append({
                "filename": image.filename,
                "recognized": False,
                "message": f"Xatolik: {str(e)}"
            })
    
    return {"results": results}


@router.get("/stats")
async def get_face_stats(
    db: AsyncSession = Depends(get_db),
    current_user: dict = Depends(get_current_user)
):
    """Get face recognition statistics"""
    # Get total persons
    persons_result = await db.execute(select(func.count(Person.id)))
    total_persons = persons_result.scalar()
    
    # Get active persons
    active_result = await db.execute(
        select(func.count(Person.id)).where(Person.is_active == True)
    )
    active_persons = active_result.scalar()
    
    # Get total embeddings
    embeddings_result = await db.execute(select(func.count(Embedding.id)))
    total_embeddings = embeddings_result.scalar()
    
    # Get FAISS stats
    faiss_count = faiss_service.get_vector_count()
    
    return {
        "total_persons": total_persons,
        "active_persons": active_persons,
        "total_embeddings": total_embeddings,
        "faiss_vectors": faiss_count,
        "similarity_threshold": settings.similarity_threshold,
        "max_images_per_person": settings.max_images_per_person,
        "embeddings_per_person": settings.embeddings_per_person
    }
