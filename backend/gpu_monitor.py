"""
GPU Memory Monitoring and Optimization Utilities
For RTX 4060 8GB on Ubuntu 22.04
"""
import torch
import gc
import os
from typing import Dict, Optional


class GPUMonitor:
    """Monitor and optimize GPU memory usage"""
    
    def __init__(self):
        self.gpu_available = torch.cuda.is_available()
        if self.gpu_available:
            self.device_name = torch.cuda.get_device_name(0)
            self.total_memory = torch.cuda.get_device_properties(0).total_memory / 1024**3
        else:
            self.device_name = "No GPU"
            self.total_memory = 0
    
    def get_memory_info(self) -> Dict[str, float]:
        """Get current GPU memory usage"""
        if not self.gpu_available:
            return {
                'allocated': 0,
                'reserved': 0,
                'free': 0,
                'total': 0,
                'utilization': 0
            }
        
        allocated = torch.cuda.memory_allocated() / 1024**3
        reserved = torch.cuda.memory_reserved() / 1024**3
        free = self.total_memory - reserved
        utilization = (allocated / self.total_memory) * 100
        
        return {
            'allocated': allocated,
            'reserved': reserved,
            'free': free,
            'total': self.total_memory,
            'utilization': utilization
        }
    
    def print_memory_status(self, prefix: str = ""):
        """Print formatted memory status"""
        info = self.get_memory_info()
        
        print(f"\n{'='*60}")
        if prefix:
            print(f"{prefix}")
        print(f"GPU: {self.device_name}")
        print(f"Total VRAM: {info['total']:.2f} GB")
        print(f"Allocated: {info['allocated']:.2f} GB ({info['utilization']:.1f}%)")
        print(f"Reserved: {info['reserved']:.2f} GB")
        print(f"Free: {info['free']:.2f} GB")
        print(f"{'='*60}\n")
    
    def clear_cache(self):
        """Clear GPU cache and run garbage collection"""
        if self.gpu_available:
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
        gc.collect()
        print("✓ GPU cache cleared")
    
    def get_recommendations(self) -> list:
        """Get optimization recommendations based on current usage"""
        info = self.get_memory_info()
        recommendations = []
        
        if info['utilization'] > 90:
            recommendations.append("⚠️  CRITICAL: GPU memory usage >90%")
            recommendations.append("  → Enable 4bit quantization in config.py")
            recommendations.append("  → Reduce image resolution to 384x384")
            recommendations.append("  → Use sequential model loading")
        
        elif info['utilization'] > 75:
            recommendations.append("⚠️  WARNING: GPU memory usage >75%")
            recommendations.append("  → Consider enabling 4bit quantization")
            recommendations.append("  → Reduce num_inference_steps to 20")
        
        elif info['utilization'] < 50:
            recommendations.append("✓ Good: GPU memory usage is healthy")
            recommendations.append("  → You can increase image resolution if needed")
            recommendations.append("  → You can increase num_inference_steps for quality")
        
        if not self.gpu_available:
            recommendations.append("❌ No GPU detected")
            recommendations.append("  → Check NVIDIA drivers: nvidia-smi")
            recommendations.append("  → Verify CUDA installation")
        
        return recommendations
    
    def optimize_for_rtx4060(self):
        """Apply RTX 4060 specific optimizations"""
        if not self.gpu_available:
            print("No GPU available, skipping optimizations")
            return
        
        print("Applying RTX 4060 8GB optimizations...")
        
        # Enable TF32 for faster computation (Ampere and newer)
        if torch.cuda.is_available():
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
            print("✓ TF32 enabled for faster computation")
        
        # Enable cuDNN benchmark
        torch.backends.cudnn.benchmark = True
        print("✓ cuDNN benchmark mode enabled")
        
        # Clear cache
        self.clear_cache()
        
        print("✓ RTX 4060 optimizations applied")


def check_xformers():
    """Check if xformers is installed and working"""
    try:
        import xformers
        import xformers.ops
        print(f"✓ xformers installed: version {xformers.__version__}")
        return True
    except ImportError:
        print("❌ xformers not installed")
        print("   Install with: pip install xformers --index-url https://download.pytorch.org/whl/cu121")
        return False


def check_bitsandbytes():
    """Check if bitsandbytes is installed"""
    try:
        import bitsandbytes as bnb
        print(f"✓ bitsandbytes installed: version {bnb.__version__}")
        return True
    except ImportError:
        print("❌ bitsandbytes not installed")
        print("   Install with: pip install bitsandbytes")
        return False


def run_system_check():
    """Run complete system check for RTX 4060 setup"""
    print("\n" + "="*60)
    print("RTX 4060 8GB System Check")
    print("="*60 + "\n")
    
    # Check CUDA
    print("1. CUDA Check:")
    if torch.cuda.is_available():
        print(f"   ✓ CUDA available: {torch.version.cuda}")
        print(f"   ✓ GPU: {torch.cuda.get_device_name(0)}")
        total_mem = torch.cuda.get_device_properties(0).total_memory / 1024**3
        print(f"   ✓ Total VRAM: {total_mem:.2f} GB")
        
        if total_mem < 7.5:
            print(f"   ⚠️  Warning: Detected {total_mem:.2f}GB VRAM (expected ~8GB)")
    else:
        print("   ❌ CUDA not available")
        print("   → Check: nvidia-smi")
        print("   → Install NVIDIA drivers")
    
    print()
    
    # Check PyTorch
    print("2. PyTorch Check:")
    print(f"   ✓ PyTorch version: {torch.__version__}")
    print(f"   ✓ CUDA compiled: {torch.version.cuda}")
    print()
    
    # Check xformers
    print("3. xformers Check:")
    check_xformers()
    print()
    
    # Check bitsandbytes
    print("4. bitsandbytes Check:")
    check_bitsandbytes()
    print()
    
    # Check memory
    print("5. GPU Memory Status:")
    monitor = GPUMonitor()
    monitor.print_memory_status()
    
    # Recommendations
    print("6. Recommendations:")
    recommendations = monitor.get_recommendations()
    for rec in recommendations:
        print(f"   {rec}")
    
    print("\n" + "="*60)
    print("System check complete!")
    print("="*60 + "\n")


def monitor_memory_during_inference(func):
    """Decorator to monitor memory usage during function execution"""
    def wrapper(*args, **kwargs):
        monitor = GPUMonitor()
        
        print("\n--- Memory Before ---")
        monitor.print_memory_status()
        
        result = func(*args, **kwargs)
        
        print("\n--- Memory After ---")
        monitor.print_memory_status()
        
        return result
    
    return wrapper


if __name__ == "__main__":
    # Run system check
    run_system_check()
    
    # Test memory monitoring
    monitor = GPUMonitor()
    
    print("\nCurrent Memory Status:")
    monitor.print_memory_status()
    
    print("\nOptimizing for RTX 4060...")
    monitor.optimize_for_rtx4060()
    
    print("\nUpdated Memory Status:")
    monitor.print_memory_status()
