#!/usr/bin/env python3
"""
Sample bo'limlar yaratish skripti
"""

import asyncio
import sys
import os

# Add the parent directory to the Python path
sys.path.append(os.path.dirname(os.path.dirname(__file__)))

from app.db.database import AsyncSessionLocal, engine
from app.models.person import Department
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select

async def create_sample_departments():
    """Sample bo'limlar yaratish"""
    async with AsyncSessionLocal() as db:
        # Avval bo'limlar borligini tekshiramiz
        result = await db.execute(select(Department))
        existing_depts = result.scalars().all()
        
        if existing_depts:
            print(f"Jami {len(existing_depts)} ta bo'lim allaqachon mavjud.")
            for dept in existing_depts:
                print(f"  - {dept.name} (ID: {dept.id})")
            return
        
        # Sample bo'limlar
        departments_data = [
            {"name": "Boshqarma", "parent_id": None},
            {"name": "IT bo'limi", "parent_id": None},
            {"name": "HR bo'limi", "parent_id": None},
            {"name": "Moliya bo'limi", "parent_id": None},
            {"name": "Xavfsizlik bo'limi", "parent_id": None},
            {"name": "Dasturchilar guruhi", "parent_id": 2},  # IT bo'limi
            {"name": "Tarmoq guruhi", "parent_id": 2},  # IT bo'limi
            {"name": "Ma'lumotlar bazasi guruhi", "parent_id": 2},  # IT bo'limi
            {"name": "Ishga olish guruhi", "parent_id": 3},  # HR bo'limi
            {"name": "O'qitish guruhi", "parent_id": 3},  # HR bo'limi
            {"name": "Buxgalteriya", "parent_id": 4},  # Moliya bo'limi
            {"name": "Audit", "parent_id": 4},  # Moliya bo'limi
            {"name": "Jismoniy xavfsizlik", "parent_id": 5},  # Xavfsizlik bo'limi
            {"name": "Kiberxavfsizlik", "parent_id": 5},  # Xavfsizlik bo'limi
        ]
        
        # Bo'limlarni yaratamiz
        created_depts = []
        for dept_data in departments_data:
            department = Department(**dept_data)
            db.add(department)
            created_depts.append(department)
        
        await db.commit()
        
        print(f"{len(created_depts)} ta bo'lim muvaffaqiyatli yaratildi:")
        for dept in created_depts:
            print(f"  - {dept.name} (ID: {dept.id}, Parent: {dept.parent_id})")

if __name__ == "__main__":
    asyncio.run(create_sample_departments())
