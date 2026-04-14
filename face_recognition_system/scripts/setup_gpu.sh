#!/bin/bash

# GPU Setup Script for Face Recognition System
# This script sets up the environment for GPU-accelerated face recognition

echo "=== GPU Setup Script for Face Recognition System ==="

# Check if running as root
if [ "$EUID" -eq 0 ]; then
    echo "Please don't run this script as root. Use regular user with sudo privileges."
    exit 1
fi

# Check NVIDIA driver
echo "Checking NVIDIA driver..."
if ! command -v nvidia-smi &> /dev/null; then
    echo "NVIDIA driver not found. Please install NVIDIA drivers first."
    echo "Visit: https://developer.nvidia.com/cuda-downloads"
    exit 1
fi

echo "NVIDIA driver found:"
nvidia-smi

# Check CUDA
echo "Checking CUDA installation..."
if ! command -v nvcc &> /dev/null; then
    echo "CUDA not found. Please install CUDA toolkit."
    echo "Recommended: CUDA 11.8 or 12.1"
    exit 1
fi

echo "CUDA version:"
nvcc --version

# Check Python version
echo "Checking Python version..."
python_version=$(python3 --version 2>&1 | awk '{print $2}')
echo "Python version: $python_version"

# Create virtual environment if not exists
if [ ! -d "venv" ]; then
    echo "Creating virtual environment..."
    python3 -m venv venv
fi

# Activate virtual environment
echo "Activating virtual environment..."
source venv/bin/activate

# Upgrade pip
echo "Upgrading pip..."
pip install --upgrade pip

# Install GPU requirements
echo "Installing GPU requirements..."
pip install -r requirements-gpu.txt

# Check GPU availability in Python
echo "Testing GPU availability in Python..."
python3 -c "
import torch
import faiss
import numpy as np

print('=== GPU Test Results ===')
print(f'PyTorch version: {torch.__version__}')
print(f'CUDA available: {torch.cuda.is_available()}')
if torch.cuda.is_available():
    print(f'CUDA version: {torch.version.cuda}')
    print(f'GPU count: {torch.cuda.device_count()}')
    for i in range(torch.cuda.device_count()):
        print(f'GPU {i}: {torch.cuda.get_device_name(i)}')

print(f'FAISS version: {faiss.__version__}')
print(f'FAISS GPU available: {faiss.get_num_gpus()}')

# Test FAISS GPU
if faiss.get_num_gpus() > 0:
    print('Testing FAISS GPU index...')
    dimension = 512
    index = faiss.IndexHNSWFlat(dimension, 16)
    gpu_index = faiss.index_cpu_to_gpu(faiss.StandardGpuResources(), 0, index)
    print('FAISS GPU index created successfully!')
    
    # Test with dummy data
    dummy_vectors = np.random.random((100, dimension)).astype('float32')
    gpu_index.add(dummy_vectors)
    print(f'Added {dummy_vectors.shape[0]} dummy vectors to GPU index')
    
    # Test search
    query = np.random.random((1, dimension)).astype('float32')
    distances, indices = gpu_index.search(query, 5)
    print(f'Search test completed: found {len(indices[0])} results')
else:
    print('No GPUs available for FAISS')

print('=== GPU Test Complete ===')
"

# Create GPU configuration file
echo "Creating GPU configuration..."
cat > app/core/gpu_config.py << 'EOF'
"""
GPU Configuration for Face Recognition System
"""
import os
import torch
import faiss
import logging

logger = logging.getLogger(__name__)

class GPUConfig:
    """GPU configuration management"""
    
    def __init__(self):
        self.gpu_available = False
        self.gpu_count = 0
        self.gpu_memory = []
        self.faiss_gpu_available = False
        self._initialize_gpu()
    
    def _initialize_gpu(self):
        """Initialize GPU configuration"""
        try:
            # Check PyTorch GPU
            if torch.cuda.is_available():
                self.gpu_available = True
                self.gpu_count = torch.cuda.device_count()
                
                for i in range(self.gpu_count):
                    memory = torch.cuda.get_device_properties(i).total_memory
                    self.gpu_memory.append(memory)
                
                logger.info(f"Found {self.gpu_count} GPUs")
                for i in range(self.gpu_count):
                    logger.info(f"GPU {i}: {torch.cuda.get_device_name(i)} - {self.gpu_memory[i]/1024**3:.1f}GB")
            else:
                logger.warning("CUDA not available for PyTorch")
            
            # Check FAISS GPU
            faiss_gpu_count = faiss.get_num_gpus()
            if faiss_gpu_count > 0:
                self.faiss_gpu_available = True
                logger.info(f"FAISS GPU available: {faiss_gpu_count} GPUs")
            else:
                logger.warning("FAISS GPU not available")
                
        except Exception as e:
            logger.error(f"Error initializing GPU: {e}")
    
    def get_gpu_info(self) -> dict:
        """Get GPU information"""
        return {
            'gpu_available': self.gpu_available,
            'gpu_count': self.gpu_count,
            'gpu_memory': self.gpu_memory,
            'faiss_gpu_available': self.faiss_gpu_available,
            'cuda_version': torch.version.cuda if self.gpu_available else None
        }
    
    def set_gpu_device(self, device_id: int = 0):
        """Set current GPU device"""
        if self.gpu_available and device_id < self.gpu_count:
            torch.cuda.set_device(device_id)
            logger.info(f"Set GPU device to {device_id}")
        else:
            logger.warning(f"GPU device {device_id} not available")

# Global GPU configuration
gpu_config = GPUConfig()
EOF

# Update main application to use GPU services
echo "Updating application for GPU support..."
cat > app/core/config.py << 'EOF'
"""
Application Configuration with GPU Support
"""
import os
from typing import Optional
from pydantic_settings import BaseSettings
from app.core.gpu_config import gpu_config

class Settings(BaseSettings):
    # Database
    database_url: str = "postgresql+asyncpg://postgres:password@localhost/face_recognition"
    
    # Security
    secret_key: str = "your-secret-key-here"
    algorithm: str = "HS256"
    access_token_expire_minutes: int = 30
    
    # Face Recognition
    max_images_per_person: int = 50  # Increased for GPU processing
    face_recognition_threshold: float = 0.6
    embedding_dimension: int = 512
    
    # GPU Configuration
    use_gpu: bool = gpu_config.gpu_available
    gpu_count: int = gpu_config.gpu_count
    faiss_gpu_available: bool = gpu_config.faiss_gpu_available
    
    # Performance
    batch_size: int = 1000
    parallel_workers: int = 8
    
    # Cache
    redis_url: str = "redis://localhost:6379"
    
    # Storage
    storage_path: str = "./storage"
    
    class Config:
        env_file = ".env"

settings = Settings()
EOF

# Create GPU monitoring script
echo "Creating GPU monitoring script..."
cat > scripts/monitor_gpu.py << 'EOF'
#!/usr/bin/env python3
"""
GPU Monitoring Script for Face Recognition System
"""
import time
import psutil
import GPUtil
import nvidia_ml_py3 as nvml
from datetime import datetime

def monitor_gpu():
    """Monitor GPU usage and performance"""
    try:
        # Initialize NVML
        nvml.nvmlInit()
        
        while True:
            print(f"\n=== GPU Monitor - {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} ===")
            
            # System RAM
            ram = psutil.virtual_memory()
            print(f"System RAM: {ram.used/1024**3:.1f}GB / {ram.total/1024**3:.1f}GB ({ram.percent}%)")
            
            # GPU Information
            device_count = nvml.nvmlDeviceGetCount()
            
            for i in range(device_count):
                handle = nvml.nvmlDeviceGetHandleByIndex(i)
                
                # GPU info
                name = nvml.nvmlDeviceGetName(handle)
                info = nvml.nvmlDeviceGetMemoryInfo(handle)
                util = nvml.nvmlDeviceGetUtilizationRates(handle)
                temp = nvml.nvmlDeviceGetTemperature(handle, nvml.NVML_TEMPERATURE_GPU)
                
                print(f"\nGPU {i}: {name.decode('utf-8')}")
                print(f"  Memory: {info.used/1024**3:.1f}GB / {info.total/1024**3:.1f}GB ({info.used*100/info.total:.1f}%)")
                print(f"  Utilization: {util.gpu}% GPU, {util.memory}% Memory")
                print(f"  Temperature: {temp}°C")
            
            time.sleep(5)
            
    except KeyboardInterrupt:
        print("\nMonitoring stopped")
    except Exception as e:
        print(f"Error: {e}")

if __name__ == "__main__":
    monitor_gpu()
EOF

chmod +x scripts/monitor_gpu.py

echo ""
echo "=== GPU Setup Complete ==="
echo ""
echo "Next steps:"
echo "1. Activate virtual environment: source venv/bin/activate"
echo "2. Set environment variables: export PYTHONPATH=\$PWD:\$PYTHONPATH"
echo "3. Run the application: python app/main.py"
echo "4. Monitor GPU usage: python scripts/monitor_gpu.py"
echo ""
echo "GPU Configuration:"
python3 -c "
from app.core.gpu_config import gpu_config
print(f'GPU Available: {gpu_config.gpu_available}')
print(f'GPU Count: {gpu_config.gpu_count}')
print(f'FAISS GPU Available: {gpu_config.faiss_gpu_available}')
"
