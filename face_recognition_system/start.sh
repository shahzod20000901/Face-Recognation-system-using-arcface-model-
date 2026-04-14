#!/bin/bash

# Yuzni aniqlash tizimini ishga tushirish skripti

echo "Yuzni aniqlash tizimi ishga tushirilmoqda..."

# Docker-compose ni tekshirish
if ! command -v docker-compose &> /dev/null; then
    echo "Docker-compose o'rnatilmagan. Iltimos, avval o'rnatib ko'ring."
    exit 1
fi

# Zarur papkalarni yaratish
mkdir -p storage/faces storage/models logs

# .env faylini tekshirish
if [ ! -f .env ]; then
    echo ".env fayli topilmadi. Standart .env fayli yaratilmoqda..."
    cp .env.example .env 2>/dev/null || echo ".env faylini qo'lda yarating."
fi

# Docker-compose bilan ishga tushirish
echo "Docker konteynerlari ishga tushirilmoqda..."
docker-compose up --build -d

# Tizim tayyorligini tekshirish
echo "Tizim tayyorligi tekshirilmoqda..."
sleep 10

# Sog'liqni tekshirish
if curl -f http://localhost:8000/health &> /dev/null; then
    echo "Tizim muvaffaqiyatli ishga tushirildi!"
    echo "Web interfeysi: http://localhost:8000"
    echo "API dokumentatsiyasi: http://localhost:8000/docs"
    echo "Login: admin / 123456"
else
    echo "Tizim ishga tushirishda xatolik yuz berdi"
    echo "Loglarni tekshiring: docker-compose logs fastapi"
fi

echo "Tizim to'xtatish uchun: docker-compose down"
