#!/usr/bin/env python3
"""
Test Recognition Quality Script
Tests the face recognition system by:
1. Registering persons from ms1m_112x112 dataset
2. Testing recognition accuracy with same images
3. Measuring time performance
"""

import os
import sys
import time
import random
import requests
import numpy as np
from pathlib import Path
from datetime import datetime, timedelta
from concurrent.futures import ThreadPoolExecutor, as_completed
import json

# Add face_recognition_system to path
sys.path.insert(0, '/home/alfa/projects/INSIGHTFACE_ROOT/face_recognition_system')

# Configuration
BASE_URL = "http://localhost:8000"
LOGIN_URL = f"{BASE_URL}/auth/login"
PERSONS_URL = f"{BASE_URL}/persons/"
REGISTER_URL = f"{BASE_URL}/faces/register"
RECOGNIZE_URL = f"{BASE_URL}/faces/recognize"
STATS_URL = f"{BASE_URL}/faces/stats"

IMAGES_DIR = "/home/alfa/projects/INSIGHTFACE_ROOT/train_database_faces/ms1m_112x112"
MAX_IMAGES_PER_PERSON = 5  # Reduced for testing

# Login credentials
LOGIN_USERNAME = "admin"
LOGIN_PASSWORD = "123456"


def get_auth_token():
    """Get authentication token from the API."""
    try:
        response = requests.post(LOGIN_URL, json={
            "username": LOGIN_USERNAME,
            "password": LOGIN_PASSWORD
        })
        response.raise_for_status()
        data = response.json()
        token = data.get("access_token") or data.get("token") or data.get("access")
        if not token:
            for key in ["access_token", "auth_token", "jwt", "token", "access"]:
                if key in data:
                    token = data[key]
                    break
        return token
    except Exception as e:
        print(f"Error getting auth token: {e}")
        return None


def generate_jshshir():
    """Generate a random 14-digit JSHSHIR number."""
    return "".join([str(random.randint(0, 9)) for _ in range(14)])


def generate_name():
    """Generate a random name."""
    first_names = ["John", "Jane", "Michael", "Sarah", "David", "Emma", "James", "Emily"]
    last_names = ["Smith", "Johnson", "Williams", "Brown", "Jones", "Garcia", "Miller", "Davis"]
    middle_names = ["William", "James", "John", "Robert", "Michael", "David", "Richard", "Joseph"]
    return (
        random.choice(first_names),
        random.choice(last_names),
        random.choice(middle_names)
    )


def generate_birth_date():
    """Generate a random birth date."""
    start_date = datetime(1980, 1, 1)
    end_date = datetime(2000, 12, 31)
    delta = end_date - start_date
    random_days = random.randint(0, delta.days)
    birth_date = start_date + timedelta(days=random_days)
    return birth_date.strftime("%Y-%m-%d")


def get_person_images(person_dir):
    """Get up to MAX_IMAGES_PER_PERSON images from a person's directory."""
    images = []
    person_path = Path(person_dir)
    image_files = sorted(person_path.glob("*.jpg"), key=lambda x: int(x.stem))
    for img_file in image_files[:MAX_IMAGES_PER_PERSON]:
        images.append(img_file)
    return images


def create_person(person_id, token):
    """Create a person in the database."""
    first_name, last_name, middle_name = generate_name()
    
    person_data = {
        "jshshir": generate_jshshir(),
        "first_name": first_name,
        "last_name": last_name,
        "middle_name": middle_name,
        "birth_date": generate_birth_date(),
        "gender": random.choice(["M", "F"]),
        "department_id": "1",
        "position": "Employee",
        "rank": "Staff",
        "main_image_index": "1",
        "main_image_source": "file"
    }
    
    try:
        headers = {"Authorization": f"Bearer {token}"} if token else {}
        
        # Get images first
        person_dir = Path(IMAGES_DIR) / str(person_id)
        if not person_dir.exists():
            return None, f"Directory not found: {person_dir}"
        
        images = get_person_images(person_dir)
        if not images:
            return None, f"No images found for person {person_id}"
        
        # Prepare files for upload
        files = []
        for idx, img_path in enumerate(images, 1):
            files.append(("images", (img_path.name, open(img_path, "rb"), "image/jpeg")))
        
        response = requests.post(PERSONS_URL, data=person_data, files=files, headers=headers)
        
        # Close file handles
        for _, (_, file, _) in files:
            file.close()
        
        if response.status_code in [200, 201]:
            result = response.json()
            return result.get("id"), None
        else:
            return None, f"HTTP {response.status_code}: {response.text}"
            
    except Exception as e:
        return None, str(e)


def test_recognition(image_path, token, person_id, expected_person_id):
    """Test recognition with a specific image."""
    try:
        headers = {"Authorization": f"Bearer {token}"} if token else {}
        
        with open(image_path, "rb") as f:
            files = {"image": (image_path.name, f, "image/jpeg")}
            data = {"threshold": "0.7"}
            
            start_time = time.time()
            response = requests.post(RECOGNIZE_URL, files=files, data=data, headers=headers)
            elapsed_time = time.time() - start_time
        
        if response.status_code != 200:
            return False, elapsed_time, f"HTTP {response.status_code}"
        
        result = response.json()
        recognized = result.get("recognized", False)
        recognized_person_id = result.get("person_id")
        similarity = result.get("similarity", 0)
        
        if recognized and recognized_person_id == expected_person_id:
            return True, elapsed_time, f"Correct (sim: {similarity:.3f})"
        elif recognized:
            return False, elapsed_time, f"Wrong person (got: {recognized_person_id}, expected: {expected_person_id}, sim: {similarity:.3f})"
        else:
            return False, elapsed_time, f"Not recognized (sim: {similarity:.3f})"
            
    except Exception as e:
        return False, 0, str(e)


def run_comprehensive_test():
    """Run comprehensive test on 8 persons."""
    print("=" * 70)
    print("FACE RECOGNITION QUALITY TEST")
    print("=" * 70)
    
    # Get auth token
    print("\n1. Getting authentication token...")
    token = get_auth_token()
    if not token:
        print("   FAILED: Could not get authentication token")
        print("   Make sure the server is running on http://localhost:8000")
        return
    print("   SUCCESS: Token obtained")
    
    # Check server stats
    print("\n2. Checking server status...")
    try:
        headers = {"Authorization": f"Bearer {token}"}
        response = requests.get(STATS_URL, headers=headers)
        if response.status_code == 200:
            stats = response.json()
            print(f"   Total persons: {stats.get('total_persons', 'N/A')}")
            print(f"   Total embeddings: {stats.get('total_embeddings', 'N/A')}")
            print(f"   FAISS vectors: {stats.get('faiss_vectors', 'N/A')}")
        else:
            print(f"   WARNING: Could not get stats (HTTP {response.status_code})")
    except Exception as e:
        print(f"   WARNING: Could not get stats: {e}")
    
    # Get all person directories
    print(f"\n3. Scanning dataset directory: {IMAGES_DIR}")
    images_path = Path(IMAGES_DIR)
    if not images_path.exists():
        print(f"   ERROR: Directory does not exist: {IMAGES_DIR}")
        return
    
    person_dirs = [d for d in images_path.iterdir() if d.is_dir() and d.name.isdigit()]
    person_dirs = sorted(person_dirs, key=lambda x: int(x.name))
    
    if not person_dirs:
        print("   ERROR: No person directories found")
        return
    
    print(f"   Found {len(person_dirs)} person directories")
    
    # Limit to 8 persons for testing
    test_persons = person_dirs[:8]
    print(f"   Will test with first {len(test_persons)} persons")
    
    # Register persons
    print("\n4. Registering persons...")
    registered_persons = {}  # person_dir_id -> db_person_id
    
    for person_dir in test_persons:
        person_dir_id = int(person_dir.name)
        print(f"\n   Registering person {person_dir_id}...", end=" ")
        
        db_person_id, error = create_person(person_dir_id, token)
        
        if db_person_id:
            registered_persons[person_dir_id] = db_person_id
            print(f"SUCCESS (ID: {db_person_id})")
        else:
            print(f"FAILED: {error}")
    
    print(f"\n   Successfully registered: {len(registered_persons)}/{len(test_persons)} persons")
    
    if len(registered_persons) == 0:
        print("\n   ERROR: No persons registered. Cannot continue testing.")
        return
    
    # Test recognition
    print("\n5. Testing recognition quality...")
    
    results = {
        "correct": 0,
        "wrong": 0,
        "not_recognized": 0,
        "total_tests": 0,
        "total_time": 0,
        "similarities": []
    }
    
    for person_dir_id, db_person_id in registered_persons.items():
        person_dir = Path(IMAGES_DIR) / str(person_dir_id)
        images = get_person_images(person_dir)
        
        print(f"\n   Testing person {person_dir_id} (DB ID: {db_person_id}) with {len(images)} images...")
        
        for img_path in images:
            results["total_tests"] += 1
            
            success, elapsed_time, message = test_recognition(img_path, token, person_dir_id, db_person_id)
            results["total_time"] += elapsed_time
            
            if success:
                results["correct"] += 1
                print(f"      ✓ {img_path.name}: {message} ({elapsed_time*1000:.1f}ms)")
            else:
                if "Wrong" in message:
                    results["wrong"] += 1
                else:
                    results["not_recognized"] += 1
                print(f"      ✗ {img_path.name}: {message} ({elapsed_time*1000:.1f}ms)")
    
    # Print summary
    print("\n" + "=" * 70)
    print("TEST SUMMARY")
    print("=" * 70)
    
    total = results["total_tests"]
    if total > 0:
        accuracy = (results["correct"] / total) * 100
        avg_time = (results["total_time"] / total) * 1000
        
        print(f"\nTotal Tests: {total}")
        print(f"Correct: {results['correct']} ({results['correct']/total*100:.1f}%)")
        print(f"Wrong Person: {results['wrong']} ({results['wrong']/total*100:.1f}%)")
        print(f"Not Recognized: {results['not_recognized']} ({results['not_recognized']/total*100:.1f}%)")
        print(f"Accuracy: {accuracy:.1f}%")
        print(f"Average Recognition Time: {avg_time:.1f}ms")
        
        # Recommendations
        print("\n" + "-" * 70)
        print("RECOMMENDATIONS:")
        print("-" * 70)
        
        if accuracy >= 95:
            print("✓ EXCELLENT: Recognition quality is very high!")
        elif accuracy >= 85:
            print("✓ GOOD: Recognition quality is acceptable for production.")
        elif accuracy >= 70:
            print("⚠ FAIR: Consider improving image quality or lowering threshold.")
        else:
            print("✗ POOR: Significant issues detected. Check:")
            print("  - Face detection threshold (currently 0.5)")
            print("  - Similarity threshold (currently 0.7)")
            print("  - Image quality and preprocessing")
            print("  - FAISS index type and parameters")
        
        if avg_time < 100:
            print("✓ FAST: Recognition speed is excellent for real-time use.")
        elif avg_time < 300:
            print("✓ GOOD: Recognition speed is acceptable.")
        else:
            print("⚠ SLOW: Consider GPU optimization or index tuning.")
    else:
        print("No tests were performed.")
    
    print("\n" + "=" * 70)


if __name__ == "__main__":
    run_comprehensive_test()
