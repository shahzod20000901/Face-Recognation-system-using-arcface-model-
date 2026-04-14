import os
import logging
import torch
import faiss

logger = logging.getLogger(__name__)


class GPUConfig:
    """GPU configuration and detection for face recognition system"""
    
    def __init__(self):
        self.gpu_available = False
        self.gpu_count = 0
        self.gpu_memory = []
        self.faiss_gpu_available = False
        self.faiss_gpu_count = 0
        self._initialize_gpu()
    
    def _initialize_gpu(self):
        """Initialize GPU detection"""
        try:
            # Check PyTorch CUDA
            if torch.cuda.is_available():
                self.gpu_available = True
                self.gpu_count = torch.cuda.device_count()
                
                for i in range(self.gpu_count):
                    props = torch.cuda.get_device_properties(i)
                    memory_gb = props.total_memory / (1024**3)
                    self.gpu_memory.append({
                        'id': i,
                        'name': torch.cuda.get_device_name(i),
                        'memory_gb': round(memory_gb, 2),
                        'compute_capability': f"{props.major}.{props.minor}"
                    })
                    logger.info(f"GPU {i}: {torch.cuda.get_device_name(i)} ({memory_gb:.2f} GB)")
            else:
                logger.warning("CUDA not available for PyTorch")
            
            # Check FAISS GPU
            self.faiss_gpu_count = faiss.get_num_gpus()
            if self.faiss_gpu_count > 0:
                self.faiss_gpu_available = True
                logger.info(f"FAISS GPU available: {self.faiss_gpu_count} GPUs")
            else:
                logger.warning("FAISS GPU not available")
                
        except Exception as e:
            logger.error(f"Error initializing GPU: {e}")
    
    def get_status(self) -> dict:
        """Get GPU status information"""
        return {
            'gpu_available': self.gpu_available,
            'gpu_count': self.gpu_count,
            'gpu_memory': self.gpu_memory,
            'faiss_gpu_available': self.faiss_gpu_available,
            'faiss_gpu_count': self.faiss_gpu_count,
            'cuda_version': torch.version.cuda if self.gpu_available else None
        }
    
    def print_status(self):
        """Print GPU status to console"""
        status = self.get_status()
        print("=" * 50)
        print("GPU Status")
        print("=" * 50)
        print(f"PyTorch GPU Available: {status['gpu_available']}")
        print(f"GPU Count: {status['gpu_count']}")
        if status['gpu_available']:
            for gpu in status['gpu_memory']:
                print(f"  GPU {gpu['id']}: {gpu['name']} ({gpu['memory_gb']} GB)")
        print(f"FAISS GPU Available: {status['faiss_gpu_available']}")
        print(f"FAISS GPU Count: {status['faiss_gpu_count']}")
        print(f"CUDA Version: {status['cuda_version']}")
        print("=" * 50)


# Global GPU configuration instance
gpu_config = GPUConfig()
