#!/usr/bin/env python3
"""
System Information Check for CUDA 12.2
Checks compatibility with RTX 4060 8GB
"""
import subprocess
import sys


def run_command(cmd):
    """Run shell command and return output"""
    try:
        result = subprocess.run(cmd, shell=True, capture_output=True, text=True)
        return result.stdout.strip(), result.returncode
    except Exception as e:
        return str(e), 1


def check_nvidia_driver():
    """Check NVIDIA driver and CUDA version"""
    print("="*60)
    print("NVIDIA Driver and CUDA Check")
    print("="*60)
    
    output, code = run_command("nvidia-smi --query-gpu=driver_version,name,memory.total --format=csv,noheader")
    
    if code != 0:
        print("❌ nvidia-smi not found or failed")
        print("   Please install NVIDIA drivers")
        return False
    
    driver_info = output.split(',')
    if len(driver_info) >= 3:
        driver_version = driver_info[0].strip()
        gpu_name = driver_info[1].strip()
        memory = driver_info[2].strip()
        
        print(f"✓ Driver Version: {driver_version}")
        print(f"✓ GPU: {gpu_name}")
        print(f"✓ Memory: {memory}")
        
        # Check CUDA version
        cuda_output, _ = run_command("nvidia-smi | grep 'CUDA Version'")
        if "12.2" in cuda_output:
            print("✓ CUDA Version: 12.2")
            return True
        else:
            print(f"⚠ CUDA Version: {cuda_output}")
            print("  Expected: 12.2")
            return True  # Still compatible
    
    return False


def check_python():
    """Check Python version"""
    print("\n" + "="*60)
    print("Python Check")
    print("="*60)
    
    version = sys.version.split()[0]
    major, minor = map(int, version.split('.')[:2])
    
    print(f"Python Version: {version}")
    
    if major == 3 and minor >= 10:
        print(f"✓ Python {version} is compatible")
        return True
    else:
        print(f"❌ Python {version} is too old")
        print("   Please install Python 3.10 or newer")
        return False


def check_pytorch():
    """Check PyTorch and CUDA availability"""
    print("\n" + "="*60)
    print("PyTorch and CUDA Check")
    print("="*60)
    
    try:
        import torch
        
        print(f"✓ PyTorch Version: {torch.__version__}")
        print(f"✓ PyTorch CUDA: {torch.version.cuda}")
        
        if torch.cuda.is_available():
            print(f"✓ CUDA Available: True")
            print(f"✓ GPU: {torch.cuda.get_device_name(0)}")
            
            total_mem = torch.cuda.get_device_properties(0).total_memory / 1024**3
            print(f"✓ Total VRAM: {total_mem:.2f} GB")
            
            # Check if it's RTX 4060
            if "4060" in torch.cuda.get_device_name(0):
                print("✓ RTX 4060 detected")
            
            # Check memory
            if total_mem >= 7.5:
                print(f"✓ Sufficient VRAM for optimization")
            else:
                print(f"⚠ Only {total_mem:.2f}GB VRAM")
            
            return True
        else:
            print("❌ CUDA not available in PyTorch")
            print("   Reinstall PyTorch with CUDA support:")
            print("   pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121")
            return False
            
    except ImportError:
        print("❌ PyTorch not installed")
        print("   Install with: pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121")
        return False


def check_xformers():
    """Check xformers installation"""
    print("\n" + "="*60)
    print("xformers Check")
    print("="*60)
    
    try:
        import xformers
        print(f"✓ xformers Version: {xformers.__version__}")
        return True
    except ImportError:
        print("❌ xformers not installed")
        print("   Install with: pip install xformers --index-url https://download.pytorch.org/whl/cu121")
        return False


def check_dependencies():
    """Check other dependencies"""
    print("\n" + "="*60)
    print("Dependencies Check")
    print("="*60)
    
    packages = {
        'transformers': 'transformers',
        'diffusers': 'diffusers',
        'accelerate': 'accelerate',
        'prophet': 'prophet',
    }
    
    all_ok = True
    for name, import_name in packages.items():
        try:
            module = __import__(import_name)
            version = getattr(module, '__version__', 'unknown')
            print(f"✓ {name}: {version}")
        except ImportError as e:
            print(f"❌ {name} import failed: {e}")
            all_ok = False
        except Exception as e:
            # Some modules might have import warnings but still work
            print(f"⚠ {name}: Warning during import - {e}")
            # Try to get version anyway
            try:
                module = __import__(import_name)
                version = getattr(module, '__version__', 'unknown')
                print(f"  → {name} is available: {version}")
            except:
                all_ok = False
    
    return all_ok


def main():
    """Run all checks"""
    print("\n" + "#"*60)
    print("# RTX 4060 8GB System Check (CUDA 12.2)")
    print("#"*60 + "\n")
    
    results = {
        'NVIDIA Driver': check_nvidia_driver(),
        'Python': check_python(),
        'PyTorch & CUDA': check_pytorch(),
        'xformers': check_xformers(),
        'Dependencies': check_dependencies(),
    }
    
    # Summary
    print("\n" + "="*60)
    print("Summary")
    print("="*60)
    
    for check, passed in results.items():
        status = "✓ PASS" if passed else "✗ FAIL"
        print(f"{check:20s}: {status}")
    
    all_passed = all(results.values())
    
    print("\n" + "="*60)
    if all_passed:
        print("✓ ALL CHECKS PASSED!")
        print("\nYour system is ready for RTX 4060 8GB optimization")
        print("\nNext steps:")
        print("  1. Run: python test_rtx4060.py")
        print("  2. Start: python cli.py --gpu")
    else:
        print("✗ SOME CHECKS FAILED")
        print("\nPlease fix the issues above")
        print("Refer to: INSTALL_RTX4060.md or QUICKSTART_CUDA12.2.md")
    print("="*60 + "\n")
    
    return 0 if all_passed else 1


if __name__ == "__main__":
    sys.exit(main())
