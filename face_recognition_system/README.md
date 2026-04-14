# Yuzni Aniqlash Tizimi (Face Recognition System)

Production-darajali yuzni aniqlash tizimi InsightFace va FAISS texnologiyalari asosida.

## Xususiyatlari

- **Yuzni aniqlash**: RetinaFace (InsightFace) yordamida
- **Yuz embeddinglari**: ArcFace (buffalo_l ONNX) modeli
- **Vektor ma'lumotlar bazasi**: FAISS (IVF + PQ) millionlab identifikatorlarni qo'llab-quvvatlaydi
- **Ma'lumotlar bazasi**: PostgreSQL asinxron operatsiyalar bilan
- **Autentifikatsiya**: JWT token (24 soat amal qiladi)
- **Web interfeysi**: Bootstrap va JavaScript asosida
- **Docker konteynerizatsiya**: To'liq ishchi docker-compose sozlamasi

## Arxitektura

```
1. Yuzni aniqlash (Face Detection) -> RetinaFace
2. Yuz embeddinglari (Face Embedding) -> ArcFace  
3. Embeddinglarni saqlash -> FAISS
4. Metama'lumotlarni saqlash -> PostgreSQL
5. Tanish -> Vektor o'xshashlik qidiruvi (cosine similarity)
```

## Texnologiyalar

- **Backend**: FastAPI (Python 3.11)
- **Ma'lumotlar bazasi**: PostgreSQL 15
- **Vektor ma'lumotlar bazasi**: FAISS (IVF + PQ)
- **ORM**: SQLAlchemy (asinxron)
- **Autentifikatsiya**: JWT
- **Rasmni qayta ishlash**: OpenCV
- **AI/ML**: InsightFace (buffalo_l ONNX)
- **Saqlash**: Lokal fayl tizimi
- **Konteynerizatsiya**: Docker + docker-compose

## O'rnatish

### Talablar

- Docker va docker-compose
- Python 3.11+ (mahalliy ishlash uchun)
- GPU (ixtiyoriy, InsightFace uchun)

### Docker bilan ishga tushirish

1. Repozitoriyani kloning:
```bash
git clone <repository-url>
cd face_recognition_system
```

2. Docker-compose bilan ishga tushiring:
```bash
docker-compose up --build
```

3. Tizim quyidagi manzillarda mavjud bo'ladi:
- API: http://localhost:8000
- Web interfeysi: http://localhost:8000
- Swagger docs: http://localhost:8000/docs
- ReDoc: http://localhost:8000/redoc

### Mahalliy o'rnatish

1. Virtual muhit yarating:
```bash
python -m venv venv
source venv/bin/activate  # Linux/Mac
# yoki
venv\Scripts\activate  # Windows
```

2. Dependentsiyalarni o'rnatish:
```bash
pip install -r requirements.txt
```

3. Ma'lumotlar bazasini o'rnatish:
```bash
# PostgreSQL o'rnatilgan bo'lishi kerak
# .env faylida sozlamalarni tekshiring
```

4. Migratsiyalarni bajarish:
```bash
alembic upgrade head
```

5. Ilovani ishga tushirish:
```bash
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

## Sozlamalar

`.env` faylida quyidagi sozlamalarni topishingiz mumkin:

```env
DATABASE_URL=postgresql+asyncpg://postgres:postgres@localhost:5432/face_recognition
SECRET_KEY=your-secret-key-here-change-in-production
ALGORITHM=HS256
ACCESS_TOKEN_EXPIRE_MINUTES=1440
FAISS_INDEX_PATH=/app/storage/models/faiss.index
STORAGE_PATH=/app/storage/faces
SIMILARITY_THRESHOLD=0.6
MAX_IMAGES_PER_PERSON=10
EMBEDDINGS_PER_PERSON=5
```

## API Endpointlar

### Autentifikatsiya
- `POST /auth/login` - Tizimga kirish
- `GET /auth/me` - Joriy foydalanuvchi ma'lumotlari

### Shaxslar boshqaruvi
- `POST /persons` - Yangi shaxs qo'shish
- `GET /persons` - Shaxslar ro'yxati
- `GET /persons/{id}` - Shaxs ma'lumotlari
- `PUT /persons/{id}` - Shaxsni yangilash
- `DELETE /persons/{id}` - Shaxsni o'chirish
- `POST /persons/{id}/images` - Shaxs rasmlarini yuklash

### Bo'limlar boshqaruvi
- `POST /departments` - Yangi bo'lim qo'shish
- `GET /departments` - Bo'limlar ro'yxati
- `GET /departments/tree` - Bo'limlar daraxt tuzilmasi
- `GET /departments/{id}` - Bo'lim ma'lumotlari
- `PUT /departments/{id}` - Bo'limni yangilash
- `DELETE /departments/{id}` - Bo'limni o'chirish

### Yuzni aniqlash
- `POST /faces/register` - Yuzni ro'yxatdan o'tkazish
- `POST /faces/recognize` - Yuzni aniqlash
- `POST /faces/recognize-batch` - Ko'plab rasmlardan aniqlash
- `GET /faces/stats` - Statistika

## Ma'lumotlar bazasi sxemasi

### persons jadvali
- `id` - Asosiy kalit
- `jshshir` - 14 raqam, unikal
- `first_name`, `last_name`, `middle_name` - F.I.O.
- `birth_date` - Tug'ilgan sana
- `gender` - Jinsi (M/F)
- `department_id` - Bo'lim ID
- `position` - Lavozim
- `rank` - Darajasi
- `is_active` - Faollik holati
- `image_count` - Rasmlar soni
- `created_at`, `updated_at` - Vaqt belgilari

### departments jadvali
- `id` - Asosiy kalit
- `name` - Bo'lim nomi
- `parent_id` - Ota bo'lim ID (chegaralanmagan chuqurlik)

### embeddings jadvali
- `id` - Asosiy kalit
- `person_id` - Shaxs ID
- `vector_id` - FAISS indeks ID
- `created_at` - Yaratilgan vaqti

## Foydalanish

### 1. Tizimga kirish

```bash
curl -X POST "http://localhost:8000/auth/login" \
  -H "Content-Type: application/json" \
  -d '{"username": "admin", "password": "123456"}'
```

### 2. Yangi shaxs qo'shish

```bash
curl -X POST "http://localhost:8000/persons" \
  -H "Authorization: Bearer <token>" \
  -H "Content-Type: application/json" \
  -d '{
    "jshshir": "12345678901234",
    "first_name": "Ali",
    "last_name": "Valiyev",
    "middle_name": "Vali o'g'li",
    "birth_date": "1990-01-01",
    "gender": "M",
    "department_id": 1,
    "position": "Dasturchi",
    "rank": "Junior"
  }'
```

### 3. Yuzni aniqlash

```bash
curl -X POST "http://localhost:8000/faces/recognize" \
  -H "Authorization: Bearer <token>" \
  -F "image=@face_image.jpg" \
  -F "threshold=0.6"
```

## Cheklovlar

- Har bir shaxs uchun maksimum 10 ta rasm
- Har bir shaxs uchun 3-5 ta embedding
- Rasm hajmi maksimum 750 KB
- JSHSHIR 14 ta raqamdan iborat bo'lishi shart
- Rasm formatlari: JPG/PNG

## Ishlash tamoyili

1. **Ro'yxatdan o'tkazish**:
   - Bir nechta rasmlar yuklanadi
   - Har bir rasmdan yuz aniqlanadi
   - Yuzlardan embeddinglar olinadi
   - Embeddinglar FAISS ga qo'shiladi
   - Ma'lumotlar PostgreSQL ga saqlanadi

2. **Aniqlash**:
   - Rasm yuklanadi
   - Yuz aniqlanadi
   - Embedding olinadi
   - FAISS da qidiruv amalga oshiriladi
   - O'xshashlik chegarasiga qarab natija qaytariladi

## Monitoring

- `GET /health` - Tizim salomatligi
- `GET /faces/stats` - Yuzni aniqlash statistikasi
- Log fayllari: `logs/app.log`, `logs/errors.log`

## Ishlab chiqish

### Yangi migratsiya qo'shish

```bash
alembic revision --autogenerate -m "Migration description"
alembic upgrade head
```

### Testlarni ishga tushirish

```bash
pytest tests/
```

### Docker loglarini ko'rish

```bash
docker-compose logs -f fastapi
docker-compose logs -f postgres
```

## Xavfsizlik

- Barcha endpointlar JWT token bilan himoyalangan
- Rasm hajmi va formati validatsiya qilinadi
- SQL injection va XSS hujumlaridan himoya
- CORS middleware
- Security headers

## Muammolar va yechimlar

### InsightFace model yuklanmaydi
- Internet aloqasini tekshiring
- Model fayllari to'g'ri yuklanganligini tekshiring

### FASS indeks xatolik
- `storage/models` papkasini tekshiring
    - Disk bo'sh joyi yetarli ekanligini tekshiring

### PostgreSQL ulanish xatoligi
- PostgreSQL ishlayotganini tekshiring
- `.env` fayldagi sozlamalarni tekshiring
- Port va login ma'lumotlarini tekshiring

## Litsenziya

Bu loyiha MIT litsenziyasi ostida tarqatiladi.

## Muhallak

- Tizim yuqori yuklamalarni qo'llab-quvvatlash uchun mo'ljallangan
- FAISS IVF+PQ millionlar vektorlarni qayta ishlashi mumkin
- Asinxron operatsiyalar yuqori samaradorlikni ta'minlaydi
