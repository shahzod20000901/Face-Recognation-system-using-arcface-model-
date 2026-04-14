# Face Recognition System - Postman API Guide

## Talablar
- Agar rasmlarda shaxs yuzlari aniqlanmasa, shaxs qo'shilmasligi shart
- ArcFace (InsightFace) orqali yuzlarni o'qitish kerak
- Har bir shaxs uchun yuzli rasmlar yuklanishi kerak

## API Qadamlari

### 1. Login (Token olish)
```
POST http://localhost:8000/auth/login
Content-Type: application/json

{
    "username": "admin",
    "password": "123456"
}
```

**Javob:**
```json
{
    "access_token": "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9...",
    "token_type": "bearer",
    "expires_in": 86400
}
```

### 2. Bo'limlarni olish (Departments)
```
GET http://localhost:8000/departments/tree
Authorization: Bearer <access_token>
```

**Javob:**
```json
[
    {
        "id": 1,
        "name": "Boshqarma",
        "parent_id": null,
        "created_at": "2026-04-13T05:52:25.536686+00:00",
        "children_count": 0,
        "persons_count": 0,
        "children": []
    },
    {
        "id": 2,
        "name": "IT bo'limi",
        "parent_id": null,
        "created_at": "2026-04-13T05:52:25.536686+00:00",
        "children_count": 3,
        "persons_count": 0,
        "children": [
            {
                "id": 6,
                "name": "Dasturchilar guruhi",
                "parent_id": 2,
                "created_at": "2026-04-13T05:52:25.536686+00:00",
                "children_count": 0,
                "persons_count": 0,
                "children": []
            }
        ]
    }
]
```

### 3. Yangi shaxs yaratish (Person Creation)
```
POST http://localhost:8000/persons/
Authorization: Bearer <access_token>
Content-Type: application/json

{
    "jshshir": "12345678901234",
    "first_name": "John",
    "last_name": "Doe",
    "middle_name": "Smith",
    "birth_date": "1990-01-01",
    "gender": "M",
    "department_id": 2,
    "position": "Injiner dasturchi",
    "rank": "Xodim"
}
```

**Javob:**
```json
{
    "jshshir": "12345678901234",
    "first_name": "John",
    "last_name": "Doe",
    "middle_name": "Smith",
    "birth_date": "1990-01-01",
    "gender": "M",
    "department_id": 2,
    "position": "Injiner dasturchi",
    "rank": "Xodim",
    "is_active": true,
    "id": 10,
    "image_count": 0,
    "created_at": "2026-04-13T06:55:00.000000Z",
    "updated_at": null,
    "department_name": "IT bo'limi"
}
```

### 4. Rasmlar yuklash (Image Upload with Face Detection)
```
POST http://localhost:8000/persons/{person_id}/images
Authorization: Bearer <access_token>
Content-Type: multipart/form-data

Form Data:
- images: [file1.jpg, file2.jpg, file3.jpg]
```

**Muhim:**
- Rasmlarda yuz bo'lishi shart
- Bir rasmida faqat bitta yuz bo'lishi kerak
- Maksimal fayl hajmi: 750 KB
- Qabul qilinadigan formatlar: JPG, PNG

**Muvaffaqiyatli javob:**
```json
{
    "message": "Uploaded 3 images, added 3 embeddings",
    "uploaded_images": [
        "abc123-def456-789012.jpg",
        "def456-ghi789-012345.jpg",
        "ghi789-jkl012-345678.jpg"
    ],
    "total_images": 3
}
```

**Xatolik (yuz aniqlanmagan):**
```json
{
    "detail": "No face detected in image"
}
```

**Xatolik (bir nechta yuz):**
```json
{
    "detail": "Multiple faces detected. Only one person allowed per image."
}
```

### 5. Shaxslar ro'yxati (Get Persons)
```
GET http://localhost:8000/persons/
Authorization: Bearer <access_token>
```

### 6. Bitta shaxs ma'lumotlari (Get Person)
```
GET http://localhost:8000/persons/{person_id}
Authorization: Bearer <access_token>
```

## Postman Collection JSON

```json
{
    "info": {
        "name": "Face Recognition System",
        "schema": "https://schema.getpostman.com/json/collection/v2.1.0/collection.json"
    },
    "variable": [
        {
            "key": "base_url",
            "value": "http://localhost:8000"
        },
        {
            "key": "access_token",
            "value": ""
        }
    ],
    "item": [
        {
            "name": "Login",
            "request": {
                "method": "POST",
                "header": [
                    {
                        "key": "Content-Type",
                        "value": "application/json"
                    }
                ],
                "body": {
                    "mode": "raw",
                    "raw": "{\n    \"username\": \"admin\",\n    \"password\": \"123456\"\n}"
                },
                "url": {
                    "raw": "{{base_url}}/auth/login",
                    "host": ["{{base_url}}"],
                    "path": ["auth", "login"]
                }
            },
            "event": [
                {
                    "listen": "test",
                    "script": {
                        "exec": [
                            "if (pm.response.code === 200) {",
                            "    const response = pm.response.json();",
                            "    pm.collectionVariables.set('access_token', response.access_token);",
                            "}"
                        ]
                    }
                }
            ]
        },
        {
            "name": "Get Departments",
            "request": {
                "method": "GET",
                "header": [
                    {
                        "key": "Authorization",
                        "value": "Bearer {{access_token}}"
                    }
                ],
                "url": {
                    "raw": "{{base_url}}/departments/tree",
                    "host": ["{{base_url}}"],
                    "path": ["departments", "tree"]
                }
            }
        },
        {
            "name": "Create Person",
            "request": {
                "method": "POST",
                "header": [
                    {
                        "key": "Authorization",
                        "value": "Bearer {{access_token}}"
                    },
                    {
                        "key": "Content-Type",
                        "value": "application/json"
                    }
                ],
                "body": {
                    "mode": "raw",
                    "raw": "{\n    \"jshshir\": \"12345678901234\",\n    \"first_name\": \"John\",\n    \"last_name\": \"Doe\",\n    \"middle_name\": \"Smith\",\n    \"birth_date\": \"1990-01-01\",\n    \"gender\": \"M\",\n    \"department_id\": 2,\n    \"position\": \"Injiner dasturchi\",\n    \"rank\": \"Xodim\"\n}"
                },
                "url": {
                    "raw": "{{base_url}}/persons/",
                    "host": ["{{base_url}}"],
                    "path": ["persons"]
                }
            }
        },
        {
            "name": "Upload Images",
            "request": {
                "method": "POST",
                "header": [
                    {
                        "key": "Authorization",
                        "value": "Bearer {{access_token}}"
                    }
                ],
                "body": {
                    "mode": "formdata",
                    "formdata": [
                        {
                            "key": "images",
                            "type": "file",
                            "src": []
                        }
                    ]
                },
                "url": {
                    "raw": "{{base_url}}/persons/{{person_id}}/images",
                    "host": ["{{base_url}}"],
                    "path": ["persons", "{{person_id}}", "images"]
                }
            }
        }
    ]
}
```

## Muhim Eslatmalar

1. **Yuz aniqlash majburiy:** Rasmlar yuklashdan oldin yuzni aniqlash tekshiruvidan o'tishi kerak
2. **ArcFace o'qitish:** InsightFace (ArcFace) orqali yuz embedding lari olinadi
3. **Bir shaxs bir rasm:** Har bir rasmida faqat bitta shaxs bo'lishi kerak
4. **Sifatli rasmlar:** Yuz aniq ko'rinadigan, yoritilgan rasmlar yuklang
5. **Maksimal hajm:** Har bir rasm 750 KB dan oshmasligi kerak

## Test Qilish Tartibi

1. Login qilib token oling
2. Departments orqali bo'lim ID sini oling
3. Yangi shaxs yarating
4. Shaxs ID sini oling
5. Yuzli rasmlarni yuklang
6. Natijani tekshiring

Agar rasm yuklanmasa, backend loglarini tekshiring:
```bash
tail -f backend.log
```
