from fastapi import APIRouter, HTTPException, status, Depends, UploadFile, File, Form
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select, delete
from typing import List, Optional
from datetime import date, datetime
import os
import uuid
import aiofiles
import logging

from pydantic import BaseModel, validator

from app.db.database import get_db
from app.models.person import Person, Department, Embedding
from app.core.auth import get_current_user
from app.core.config import settings
from app.services.face_service import face_service
from app.services.faiss_service import faiss_service

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/persons", tags=["persons"])


# ============================
# Pydantic Schemas
# ============================

class PersonBase(BaseModel):
    jshshir: str
    first_name: str
    last_name: str
    middle_name: str
    birth_date: date
    gender: str
    department_id: int
    position: str
    rank: str
    is_active: bool = True

    @validator("jshshir")
    def validate_jshshir(cls, v):
        if len(v) != 14 or not v.isdigit():
            raise ValueError("JSHSHIR must be exactly 14 digits")
        return v

    @validator("gender")
    def validate_gender(cls, v):
        if v.upper() not in ["M", "F"]:
            raise ValueError("Gender must be M or F")
        return v.upper()


class PersonCreate(PersonBase):
    pass


class PersonUpdate(BaseModel):
    first_name: Optional[str] = None
    last_name: Optional[str] = None
    middle_name: Optional[str] = None
    birth_date: Optional[date] = None
    gender: Optional[str] = None
    department_id: Optional[int] = None
    position: Optional[str] = None
    rank: Optional[str] = None
    is_active: Optional[bool] = None

    @validator("gender")
    def validate_gender(cls, v):
        if v is not None and v.upper() not in ["M", "F"]:
            raise ValueError("Gender must be M or F")
        return v.upper() if v else v


class PersonResponse(PersonBase):
    id: int
    image_count: int
    primary_image: Optional[str] = None
    created_at: datetime
    updated_at: Optional[datetime] = None
    department_name: Optional[str] = None

    class Config:
        from_attributes = True


# ============================
# Endpoints
# ============================

@router.post("/")
async def create_person(
    jshshir: str = Form(...),
    first_name: str = Form(...),
    last_name: str = Form(...),
    middle_name: str = Form(...),
    birth_date: str = Form(...),
    gender: str = Form(...),
    department_id: int = Form(...),
    position: str = Form(...),
    rank: str = Form(...),
    images: List[UploadFile] = File(default=[]),
    main_image_index: Optional[int] = Form(None),
    main_image_source: Optional[str] = Form(None),
    db: AsyncSession = Depends(get_db),
    current_user: dict = Depends(get_current_user),
):
    """Create a new person with images using form-data"""

    # Validate JSHSHIR
    if len(jshshir) != 14 or not jshshir.isdigit():
        raise HTTPException(status_code=400, detail="JSHSHIR must be exactly 14 digits")

    # Validate gender
    if gender.upper() not in ["M", "F"]:
        raise HTTPException(status_code=400, detail="Gender must be M or F")

    # Check existing
    result = await db.execute(select(Person).where(Person.jshshir == jshshir))
    if result.scalar_one_or_none():
        raise HTTPException(status_code=400, detail="Person with this JSHSHIR already exists")

    # Validate department
    result = await db.execute(select(Department).where(Department.id == department_id))
    department = result.scalar_one_or_none()
    if not department:
        raise HTTPException(status_code=404, detail="Department not found")

    # Parse birth_date
    try:
        from datetime import datetime
        parsed_date = datetime.strptime(birth_date, "%Y-%m-%d").date()
    except ValueError:
        raise HTTPException(status_code=400, detail="Invalid birth_date format, expected YYYY-MM-DD")

    # Process images first (validate face detection before creating person)
    uploaded = []
    embeddings = []
    valid_images = []

    if images:
        if len(images) > settings.max_images_per_person:
            raise HTTPException(status_code=400, detail=f"Maximum {settings.max_images_per_person} images allowed")

        for img in images:
            if not img.content_type.startswith("image/"):
                continue

            data = await img.read()

            # Validate image has a face
            ok, msg = face_service.validate_image(data)
            if not ok:
                logger.warning(f"Rasm validatsiyasida xatolik: {msg}")
                continue

            # Try to extract embedding
            logger.info(f"Processing image {len(embeddings)+1} for embedding extraction...")
            emb, ok = face_service.process_image_for_registration(data)
            if ok and emb is not None:
                valid_images.append((img, data, emb))
                embeddings.append(emb)
                logger.info(f"Image {len(embeddings)} processed successfully, embedding shape: {emb.shape}")
            else:
                logger.warning(f"embedding olishda xatolik yuz berdi")
        
        logger.info(f"Image processing loop completed. Total embeddings: {len(embeddings)}")

    # If no valid faces found, reject the request
    if images and not embeddings:
        raise HTTPException(status_code=400, detail="Rasmda shaxs yuzi aniqlanmadi!")

    # Check that ALL images had valid faces detected
    if images:
        image_files = [img for img in images if img.content_type.startswith("image/")]
        if image_files and len(valid_images) != len(image_files):
            raise HTTPException(status_code=400, detail="Ba'zi rasmlarda shaxs yuzi aniqlanmadi! Iltimos, faqat aniq yuzli rasmlar yuklang.")

    # Check if face already exists in database (recognition)
    logger.info(f"Checking {len(embeddings)} embeddings for duplicates in FAISS...")
    if embeddings:
        for i, emb in enumerate(embeddings):
            logger.info(f"Searching embedding {i+1}/{len(embeddings)} in FAISS...")
            similarities, indices = faiss_service.search_similar(emb.reshape(1, -1), k=1)
            logger.info(f"FAISS search result: similarities={similarities}, indices={indices}")
            if len(similarities) > 0 and similarities[0] >= settings.similarity_threshold:
                # Face already exists in database
                existing_vector_id = int(indices[0])
                # Find the person with this embedding
                result = await db.execute(
                    select(Person, Embedding).join(Embedding).where(Embedding.vector_id == existing_vector_id)
                )
                existing = result.first()
                if existing:
                    person, _ = existing
                    raise HTTPException(
                        status_code=409, 
                        detail=f"Shaxs bazada mavjud! (JSHSHIR: {person.jshshir}, Name: {person.first_name} {person.last_name}). O'xshashlik: {similarities[0]:.2%}"
                    )
        
        logger.info("Duplicate check completed - no duplicates found")

    # Create person in database only after validating faces and checking recognition
    logger.info(f"Creating person in database with JSHSHIR: {jshshir}")
    db_person = Person(
        jshshir=jshshir,
        first_name=first_name,
        last_name=last_name,
        middle_name=middle_name,
        birth_date=parsed_date,
        gender=gender.upper(),
        department_id=department_id,
        position=position,
        rank=rank,
        is_active=True,
        image_count=0
    )
    db.add(db_person)
    logger.info("Person added to session, committing...")
    await db.commit()
    logger.info(f"Database commit successful, person ID: {db_person.id}")
    await db.refresh(db_person)
    logger.info("Person refreshed from database")

    # Save images and embeddings
    if valid_images:
        person_dir = os.path.join(settings.storage_path, str(db_person.id))
        os.makedirs(person_dir, exist_ok=True)

        for img, data, emb in valid_images:
            ext = os.path.splitext(img.filename)[1]
            filename = f"{uuid.uuid4()}{ext}"
            path = os.path.join(person_dir, filename)

            async with aiofiles.open(path, "wb") as f:
                await f.write(data)

            uploaded.append(filename)

        # Save embeddings to FAISS
        if embeddings:
            logger.info(f"Averaging {len(embeddings)} embeddings for FAISS")
            avg = face_service.average_embeddings(embeddings) if len(embeddings) > 1 else embeddings[0]
            logger.info(f"Adding averaged embedding to FAISS for person {db_person.id}")
            ids = faiss_service.add_vectors(avg.reshape(1, -1), [db_person.id])
            logger.info(f"FAISS returned vector_id: {ids[0]}")
            db.add(Embedding(person_id=db_person.id, vector_id=ids[0]))
            logger.info(f"Database embedding record added")

        db_person.image_count = len(uploaded)
        
        # Set primary image based on user selection
        if main_image_index is not None and main_image_source and main_image_index < len(uploaded):
            db_person.primary_image = uploaded[main_image_index]
        elif len(uploaded) > 0:
            # Default to first image if no selection
            db_person.primary_image = uploaded[0]
        
        await db.commit()

    return {
        "id": db_person.id,
        "jshshir": db_person.jshshir,
        "first_name": db_person.first_name,
        "last_name": db_person.last_name,
        "middle_name": db_person.middle_name,
        "birth_date": db_person.birth_date.isoformat(),
        "gender": db_person.gender,
        "department_id": db_person.department_id,
        "department_name": department.name,
        "position": db_person.position,
        "rank": db_person.rank,
        "is_active": db_person.is_active,
        "image_count": db_person.image_count,
        "uploaded_images": uploaded,
        "created_at": db_person.created_at.isoformat() if db_person.created_at else None,
    }


@router.get("/", response_model=List[PersonResponse])
async def get_persons(
    skip: int = 0,
    limit: int = 100,
    department_id: Optional[int] = None,
    is_active: Optional[bool] = None,
    db: AsyncSession = Depends(get_db),
    current_user: dict = Depends(get_current_user),
):
    query = select(Person, Department.name).join(Department)

    if department_id:
        query = query.where(Person.department_id == department_id)
    if is_active is not None:
        query = query.where(Person.is_active == is_active)

    query = query.offset(skip).limit(limit).order_by(Person.created_at.desc())

    result = await db.execute(query)

    persons = []
    for person, dept_name in result:
        response = PersonResponse.from_orm(person)
        response.department_name = dept_name
        persons.append(response)

    return persons


@router.get("/{person_id}", response_model=PersonResponse)
async def get_person(
    person_id: int,
    db: AsyncSession = Depends(get_db),
    current_user: dict = Depends(get_current_user),
):
    result = await db.execute(
        select(Person, Department.name)
        .join(Department)
        .where(Person.id == person_id)
    )

    row = result.first()
    if not row:
        raise HTTPException(status_code=404, detail="Person not found")

    person, dept_name = row
    response = PersonResponse.from_orm(person)
    response.department_name = dept_name
    return response


@router.put("/{person_id}", response_model=PersonResponse)
async def update_person(
    person_id: int,
    person_update: PersonUpdate,
    db: AsyncSession = Depends(get_db),
    current_user: dict = Depends(get_current_user),
):
    result = await db.execute(select(Person).where(Person.id == person_id))
    person = result.scalar_one_or_none()
    if not person:
        raise HTTPException(status_code=404, detail="Person not found")

    if person_update.department_id:
        result = await db.execute(select(Department).where(Department.id == person_update.department_id))
        if not result.scalar_one_or_none():
            raise HTTPException(status_code=404, detail="Department not found")

    update_data = person_update.dict(exclude_unset=True)
    for key, value in update_data.items():
        setattr(person, key, value)

    await db.commit()
    await db.refresh(person)

    dept_result = await db.execute(select(Department.name).where(Department.id == person.department_id))
    response = PersonResponse.from_orm(person)
    response.department_name = dept_result.scalar_one_or_none()
    return response


@router.delete("/{person_id}")
async def delete_person(
    person_id: int,
    db: AsyncSession = Depends(get_db),
    current_user: dict = Depends(get_current_user),
):
    result = await db.execute(select(Person).where(Person.id == person_id))
    person = result.scalar_one_or_none()
    if not person:
        raise HTTPException(status_code=404, detail="Person not found")

    await db.execute(delete(Embedding).where(Embedding.person_id == person_id))
    await db.delete(person)
    await db.commit()

    person_dir = os.path.join(settings.storage_path, str(person_id))
    if os.path.exists(person_dir):
        import shutil
        shutil.rmtree(person_dir)

    return {"message": "Person deleted successfully"}


@router.post("/{person_id}/images")
async def upload_person_images(
    person_id: int,
    images: List[UploadFile] = File(...),
    db: AsyncSession = Depends(get_db),
    current_user: dict = Depends(get_current_user),
):
    result = await db.execute(select(Person).where(Person.id == person_id))
    person = result.scalar_one_or_none()
    if not person:
        raise HTTPException(status_code=404, detail="Person not found")

    if person.image_count + len(images) > settings.max_images_per_person:
        raise HTTPException(status_code=400, detail="Maximum image limit exceeded")

    person_dir = os.path.join(settings.storage_path, str(person_id))
    os.makedirs(person_dir, exist_ok=True)

    uploaded = []
    embeddings = []

    for img in images:
        if not img.content_type.startswith("image/"):
            raise HTTPException(status_code=400, detail=f"{img.filename} is not image")

        data = await img.read()

        ok, msg = face_service.validate_image(data)
        if not ok:
            raise HTTPException(status_code=400, detail=msg)

        ext = os.path.splitext(img.filename)[1]
        filename = f"{uuid.uuid4()}{ext}"
        path = os.path.join(person_dir, filename)

        async with aiofiles.open(path, "wb") as f:
            await f.write(data)

        uploaded.append(filename)

        emb, ok = face_service.process_image_for_registration(data)
        if ok:
            embeddings.append(emb)

    if embeddings:
        avg = face_service.average_embeddings(embeddings) if len(embeddings) > 1 else embeddings[0]
        ids = faiss_service.add_vectors(avg.reshape(1, -1))

        db.add(Embedding(person_id=person_id, vector_id=ids[0]))

    person.image_count += len(uploaded)
    await db.commit()

    return {
        "uploaded_images": uploaded,
        "total_images": person.image_count,
    }
