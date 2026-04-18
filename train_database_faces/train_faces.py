#!/usr/bin/env python3
"""
Face Recognition Training Script
Trains persons by uploading their images to the face recognition system API.
"""

import os
import random
import requests
from pathlib import Path
from datetime import datetime, timedelta
from concurrent.futures import ThreadPoolExecutor, as_completed
import time

# Configuration
BASE_URL = "http://localhost:8000"
LOGIN_URL = f"{BASE_URL}/auth/login"
PERSONS_URL = f"{BASE_URL}/persons/"
IMAGES_DIR = "/home/alfa/projects/INSIGHTFACE_ROOT/train_database_faces/ms1m_112x112"
MAX_IMAGES_PER_PERSON = 10

# Fixed values
GENDER = "M"
DEPARTMENT_ID = "1"
POSITION = "Manager"
RANK = "Senior"
MAIN_IMAGE_INDEX = "1"
MAIN_IMAGE_SOURCE = "file"

# Login credentials
LOGIN_USERNAME = "admin"
LOGIN_PASSWORD = "123456"


def generate_jshshir():
    """Generate a random 14-digit JSHSHIR number."""
    return "".join([str(random.randint(0, 9)) for _ in range(14)])


def generate_first_name():
    """Generate a random first name."""
    first_names = ["John", "Jane", "Michael", "Sarah", "David", "Emma", "James", "Emily", 
                   "Robert", "Olivia", "William", "Sophia", "Richard", "Isabella", "Joseph", "Mia"]
    return random.choice(first_names)


def generate_last_name():
    """Generate a random last name."""
    last_names = ["Smith", "Johnson", "Williams", "Brown", "Jones", "Garcia", "Miller", 
                  "Davis", "Rodriguez", "Martinez", "Hernandez", "Lopez", "Gonzalez", "Wilson"]
    return random.choice(last_names)


def generate_middle_name():
    """Generate a random middle name."""
    middle_names = ["William", "James", "John", "Robert", "Michael", "David", "Richard", 
                    "Joseph", "Thomas", "Charles", "Edward", "Daniel", "Matthew", "Anthony"]
    return random.choice(middle_names)


def generate_birth_date():
    """Generate a random birth date between 1960 and 2005."""
    start_date = datetime(1960, 1, 1)
    end_date = datetime(2005, 12, 31)
    delta = end_date - start_date
    random_days = random.randint(0, delta.days)
    birth_date = start_date + timedelta(days=random_days)
    return birth_date.strftime("%Y-%m-%d")


def get_auth_token():
    """Get authentication token from the API."""
    try:
        response = requests.post(LOGIN_URL, json={
            "username": LOGIN_USERNAME,
            "password": LOGIN_PASSWORD
        })
        response.raise_for_status()
        data = response.json()
        token = data.get("token") or data.get("access")
        if not token:
            # Try alternative field names
            for key in ["access_token", "auth_token", "jwt"]:
                if key in data:
                    token = data[key]
                    break
        return token
    except requests.exceptions.RequestException as e:
        print(f"Error getting auth token: {e}")
        return None


def get_person_images(person_dir):
    """Get up to MAX_IMAGES_PER_PERSON images from a person's directory."""
    images = []
    person_path = Path(person_dir)
    
    # Get all image files and sort them numerically
    image_files = sorted(person_path.glob("*.jpg"), key=lambda x: int(x.stem))
    
    # Take only first MAX_IMAGES_PER_PERSON images
    for img_file in image_files[:MAX_IMAGES_PER_PERSON]:
        images.append(img_file)
    
    return images


def train_person(person_id, token):
    """Train a single person by uploading their data and images."""
    person_dir = Path(IMAGES_DIR) / str(person_id)
    
    if not person_dir.exists():
        print(f"Person directory {person_dir} does not exist, skipping...")
        return False
    
    # Get images
    images = get_person_images(person_dir)
    if not images:
        print(f"No images found for person {person_id}, skipping...")
        return False
    
    # Generate person data
    person_data = {
        "jshshir": generate_jshshir(),
        "first_name": generate_first_name(),
        "last_name": generate_last_name(),
        "middle_name": generate_middle_name(),
        "birth_date": generate_birth_date(),
        "gender": GENDER,
        "department_id": DEPARTMENT_ID,
        "position": POSITION,
        "rank": RANK,
        "main_image_index": MAIN_IMAGE_INDEX,
        "main_image_source": MAIN_IMAGE_SOURCE
    }
    
    # Prepare files for upload
    files = []
    for idx, img_path in enumerate(images, 1):
        files.append(("images", (img_path.name, open(img_path, "rb"), "image/jpeg")))
    
    try:
        headers = {}
        if token:
            headers["Authorization"] = f"Bearer {token}"
        
        print(f"Training person {person_id} with {len(images)} images...")
        response = requests.post(PERSONS_URL, data=person_data, files=files, headers=headers)
        
        # Close all file handles
        for _, (name, file, _) in files:
            file.close()
        
        if response.status_code in [200, 201]:
            print(f"✓ Person {person_id} trained successfully")
            return True
        else:
            print(f"✗ Person {person_id} failed: {response.status_code} - {response.text}")
            return False
            
    except requests.exceptions.RequestException as e:
        print(f"✗ Person {person_id} error: {e}")
        # Close all file handles
        for _, (name, file, _) in files:
            file.close()
        return False


def train_all_persons(max_workers=4):
    """Train all persons in the images directory."""
    # Get authentication token
    print("Getting authentication token...")
    token = get_auth_token()
    if not token:
        print("Failed to get authentication token. Exiting...")
        return
    
    print("Token obtained successfully.")
    
    # Get all person directories
    images_path = Path(IMAGES_DIR)
    person_dirs = [d for d in images_path.iterdir() if d.is_dir() and d.name.isdigit()]
    person_ids = sorted([int(d.name) for d in person_dirs])
    
    print(f"Found {len(person_ids)} persons to train")
    print(f"Using {max_workers} workers for parallel processing")
    print("-" * 50)
    
    # Train persons in parallel
    success_count = 0
    fail_count = 0
    
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {executor.submit(train_person, person_id, token): person_id for person_id in person_ids}
        
        for future in as_completed(futures):
            person_id = futures[future]
            try:
                result = future.result()
                if result:
                    success_count += 1
                else:
                    fail_count += 1
            except Exception as e:
                print(f"✗ Person {person_id} exception: {e}")
                fail_count += 1
    
    print("-" * 50)
    print(f"Training complete: {success_count} successful, {fail_count} failed")


def main():
    """Main function."""
    print("=" * 50)
    print("Face Recognition Training Script")
    print("=" * 50)
    
    # Check if images directory exists
    if not Path(IMAGES_DIR).exists():
        print(f"Error: Images directory {IMAGES_DIR} does not exist")
        return
    
    # Train all persons with GPU-accelerated parallel processing
    # Use more workers for GPU acceleration
    train_all_persons(max_workers=8)


if __name__ == "__main__":
    main()
