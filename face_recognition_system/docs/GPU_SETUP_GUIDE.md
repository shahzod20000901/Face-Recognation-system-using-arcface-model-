# GPU Setup Guide for Face Recognition System

## Overview
This guide explains how to set up GPU acceleration for the face recognition system to handle 10 million+ persons with 100 million+ images.

## Prerequisites

### Hardware Requirements
- **GPU**: NVIDIA GPU with CUDA support (RTX 3080/4090 or better)
- **VRAM**: Minimum 8GB per GPU (24GB+ recommended for large-scale)
- **RAM**: 64GB+ system RAM
- **Storage**: 1TB+ SSD for models and data
- **OS**: Linux (Ubuntu 20.04+ recommended)

### Software Requirements
- **NVIDIA Driver**: 515.65+ (latest recommended)
- **CUDA Toolkit**: 11.8 or 12.1
- **Python**: 3.8-3.11
- **Docker**: (optional) 20.10+

## Installation Steps

### 1. Install NVIDIA Drivers

```bash
# Ubuntu/Debian
sudo apt update
sudo apt install nvidia-driver-535 nvidia-cuda-toolkit

# Verify installation
nvidia-smi
```

### 2. Install CUDA Toolkit

```bash
# Download from NVIDIA website
wget https://developer.download.nvidia.com/compute/cuda/12.1.1/local_installers/cuda_12.1.1_530.30.02_linux.run
sudo sh cuda_12.1.1_530.30.02_linux.run

# Add to PATH
echo 'export PATH=/usr/local/cuda/bin:$PATH' >> ~/.bashrc
echo 'export LD_LIBRARY_PATH=/usr/local/cuda/lib64:$LD_LIBRARY_PATH' >> ~/.bashrc
source ~/.bashrc
```

### 3. Setup Python Environment

```bash
# Clone repository
git clone <repository-url>
cd face_recognition_system

# Run GPU setup script
chmod +x scripts/setup_gpu.sh
./scripts/setup_gpu.sh
```

### 4. Manual Installation (Alternative)

```bash
# Create virtual environment
python3 -m venv venv
source venv/bin/activate

# Upgrade pip
pip install --upgrade pip

# Install GPU requirements
pip install -r requirements-gpu.txt

# Verify GPU support
python -c "import torch; print(f'CUDA available: {torch.cuda.is_available()}')"
```

## Configuration

### 1. Environment Variables

```bash
# Create .env file
cat > .env << EOF
# Database
DATABASE_URL=postgresql+asyncpg://postgres:password@localhost/face_recognition

# GPU Configuration
USE_GPU=true
GPU_COUNT=4
FAISS_GPU_AVAILABLE=true

# Performance
BATCH_SIZE=1000
PARALLEL_WORKERS=8

# Redis
REDIS_URL=redis://localhost:6379

# Storage
STORAGE_PATH=./storage
EOF
```

### 2. GPU Configuration

The system automatically detects and configures GPUs. You can check the configuration:

```python
from app.core.gpu_config import gpu_config

print(f"GPU Available: {gpu_config.gpu_available}")
print(f"GPU Count: {gpu_config.gpu_count}")
print(f"FAISS GPU Available: {gpu_config.faiss_gpu_available}")
```

## Performance Optimization

### 1. Memory Management

```python
# Set GPU memory fraction
import torch
torch.cuda.set_per_process_memory_fraction(0.8)  # Use 80% of GPU memory
```

### 2. Batch Processing

```python
# Optimize batch size based on GPU memory
batch_size = 1000  # Adjust based on your GPU memory
```

### 3. Multi-GPU Usage

The system automatically distributes work across multiple GPUs:

```python
# Sharding configuration
FAISS_NUM_GPUS = 4
FAISS_SHARD_SIZE = 2500000  # 2.5M embeddings per GPU
```

## Monitoring

### 1. GPU Monitoring Script

```bash
# Monitor GPU usage in real-time
python scripts/monitor_gpu.py
```

### 2. Performance Metrics

```python
from app.services.scalable_faiss_service import scalable_faiss_service

# Get performance stats
stats = scalable_faiss_service.get_stats()
print(f"Total vectors: {stats['total_vectors']}")
print(f"GPU count: {stats['num_gpus']}")
```

## Troubleshooting

### Common Issues

1. **CUDA Out of Memory**
   ```python
   # Reduce batch size
   batch_size = 500
   
   # Clear GPU cache
   torch.cuda.empty_cache()
   ```

2. **FAISS GPU Not Available**
   ```bash
   # Check FAISS GPU support
   python -c "import faiss; print(f'GPU count: {faiss.get_num_gpus()}')"
   ```

3. **Driver Issues**
   ```bash
   # Reinstall NVIDIA drivers
   sudo apt purge nvidia-*
   sudo apt autoremove
   sudo apt install nvidia-driver-535
   ```

### Performance Tuning

1. **Optimize Index Parameters**
   ```python
   # HNSW parameters
   FAISS_M = 16  # Connectivity
   FAISS_EF_CONSTRUCTION = 200  # Build quality
   FAISS_EF_SEARCH = 50  # Search accuracy
   ```

2. **Memory Optimization**
   ```python
   # Use product quantization for large indexes
   index = faiss.IndexHNSWPQ(dimension, m, nlist)
   ```

## Scaling Guidelines

### For 1M Persons:
- **GPU**: 1x RTX 4090 (24GB)
- **RAM**: 32GB
- **Performance**: <100ms per query

### For 10M Persons:
- **GPU**: 4x RTX 4090 (24GB each)
- **RAM**: 128GB
- **Performance**: <350ms per query

### For 100M Persons:
- **GPU**: 8x A100 (80GB each)
- **RAM**: 512GB
- **Performance**: <500ms per query

## Docker Setup (Optional)

```dockerfile
FROM nvidia/cuda:12.1-runtime-ubuntu22.04

# Install dependencies
RUN apt-get update && apt-get install -y python3 python3-pip

# Copy application
COPY . /app
WORKDIR /app

# Install requirements
RUN pip install -r requirements-gpu.txt

# Run application
CMD ["python", "app/main.py"]
```

```bash
# Build and run
docker build -t face-recognition-gpu .
docker run --gpus all -p 8000:8000 face-recognition-gpu
```

## Best Practices

1. **Memory Management**
   - Monitor GPU memory usage
   - Clear cache regularly
   - Use appropriate batch sizes

2. **Performance Optimization**
   - Use hierarchical filtering
   - Implement caching strategies
   - Optimize index parameters

3. **Monitoring**
   - Track GPU utilization
   - Monitor query latency
   - Set up alerts for high usage

4. **Maintenance**
   - Update drivers regularly
   - Monitor GPU health
   - Backup index files regularly

## Support

For GPU-related issues:
1. Check NVIDIA driver version
2. Verify CUDA installation
3. Test with simple GPU operations
4. Monitor system resources

For performance issues:
1. Check GPU utilization
2. Monitor memory usage
3. Optimize batch sizes
4. Review index parameters
