from fastapi import APIRouter, HTTPException, status, Depends
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select, update, delete, func
from typing import List, Optional
from pydantic import BaseModel

from app.db.database import get_db
from app.models.person import Department, Person
from app.core.auth import get_current_user

router = APIRouter(prefix="/departments", tags=["departments"])


class DepartmentBase(BaseModel):
    name: str
    parent_id: Optional[int] = None


class DepartmentCreate(DepartmentBase):
    pass


class DepartmentUpdate(BaseModel):
    name: Optional[str] = None
    parent_id: Optional[int] = None


class DepartmentResponse(DepartmentBase):
    id: int
    created_at: str
    updated_at: Optional[str] = None
    children_count: int = 0
    persons_count: int = 0

    class Config:
        from_attributes = True


class DepartmentTree(DepartmentResponse):
    children: List['DepartmentTree'] = []


# Resolve forward reference
DepartmentTree.model_rebuild()


def _build_department_tree(departments: List[tuple], parent_id: Optional[int] = None) -> List[DepartmentTree]:
    """Recursively build department tree structure"""
    tree = []
    
    for dept, persons_count in departments:
        if dept.parent_id == parent_id:
            # Create department node
            dept_node = DepartmentTree(
                id=dept.id,
                name=dept.name,
                parent_id=dept.parent_id,
                created_at=dept.created_at.isoformat(),
                updated_at=dept.updated_at.isoformat() if dept.updated_at else None,
                persons_count=persons_count,
                children=[]
            )
            
            # Recursively add children
            dept_node.children = _build_department_tree(departments, dept.id)
            dept_node.children_count = len(dept_node.children)
            
            tree.append(dept_node)
    
    return tree


@router.post("/", response_model=DepartmentResponse)
async def create_department(
    department: DepartmentCreate,
    db: AsyncSession = Depends(get_db),
    current_user: dict = Depends(get_current_user)
):
    """Create a new department"""
    # Check if parent exists (if parent_id is provided)
    if department.parent_id:
        result = await db.execute(select(Department).where(Department.id == department.parent_id))
        if not result.scalar_one_or_none():
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Parent department not found"
            )
    
    # Create department
    db_department = Department(**department.dict())
    db.add(db_department)
    await db.commit()
    await db.refresh(db_department)
    
    return DepartmentResponse.from_orm(db_department)


@router.get("/", response_model=List[DepartmentResponse])
async def get_departments(
    skip: int = 0,
    limit: int = 100,
    parent_id: Optional[int] = None,
    db: AsyncSession = Depends(get_db),
    current_user: dict = Depends(get_current_user)
):
    """Get list of departments"""
    query = select(Department)
    
    if parent_id is not None:
        query = query.where(Department.parent_id == parent_id)
    
    query = query.offset(skip).limit(limit).order_by(Department.name)
    
    result = await db.execute(query)
    departments = result.scalars().all()
    
    return [DepartmentResponse.from_orm(dept) for dept in departments]


@router.get("/tree", response_model=List[DepartmentTree])
async def get_department_tree(
    db: AsyncSession = Depends(get_db),
    current_user: dict = Depends(get_current_user)
):
    """Get department tree structure"""
    # Get all departments with person counts
    result = await db.execute(
        select(Department, func.count(Person.id).label('persons_count'))
        .outerjoin(Person, Department.id == Person.department_id)
        .group_by(Department.id)
        .order_by(Department.name)
    )
    
    departments = result.all()
    
    # Build tree structure
    tree = _build_department_tree(departments)
    
    return tree


@router.get("/{department_id}", response_model=DepartmentResponse)
async def get_department(
    department_id: int,
    db: AsyncSession = Depends(get_db),
    current_user: dict = Depends(get_current_user)
):
    """Get department by ID"""
    result = await db.execute(select(Department).where(Department.id == department_id))
    department = result.scalar_one_or_none()
    
    if not department:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Department not found"
        )
    
    return DepartmentResponse.from_orm(department)


@router.put("/{department_id}", response_model=DepartmentResponse)
async def update_department(
    department_id: int,
    department_update: DepartmentUpdate,
    db: AsyncSession = Depends(get_db),
    current_user: dict = Depends(get_current_user)
):
    """Update department"""
    # Check if department exists
    result = await db.execute(select(Department).where(Department.id == department_id))
    department = result.scalar_one_or_none()
    
    if not department:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Department not found"
        )
    
    # Check parent department if provided
    if department_update.parent_id is not None:
        if department_update.parent_id == department_id:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Department cannot be its own parent"
            )
        
        result = await db.execute(select(Department).where(Department.id == department_update.parent_id))
        if not result.scalar_one_or_none():
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Parent department not found"
            )
    
    # Update department
    update_data = department_update.dict(exclude_unset=True)
    for field, value in update_data.items():
        setattr(department, field, value)
    
    await db.commit()
    await db.refresh(department)
    
    return DepartmentResponse.from_orm(department)


@router.delete("/{department_id}")
async def delete_department(
    department_id: int,
    db: AsyncSession = Depends(get_db),
    current_user: dict = Depends(get_current_user)
):
    """Delete department"""
    # Check if department exists
    result = await db.execute(select(Department).where(Department.id == department_id))
    department = result.scalar_one_or_none()
    
    if not department:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Department not found"
        )
    
    # Check if department has persons
    persons_result = await db.execute(
        select(func.count(Person.id)).where(Person.department_id == department_id)
    )
    persons_count = persons_result.scalar()
    
    if persons_count > 0:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Cannot delete department with persons. Move persons first."
        )
    
    # Check if department has children
    children_result = await db.execute(
        select(func.count(Department.id)).where(Department.parent_id == department_id)
    )
    children_count = children_result.scalar()
    
    if children_count > 0:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Cannot delete department with sub-departments. Move or delete sub-departments first."
        )
    
    # Delete department
    await db.delete(department)
    await db.commit()
    
    return {"message": "Department deleted successfully"}
