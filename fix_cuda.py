# FIX CUDA INSTALLATION SCRIPT
# This script will help you reinstall PyTorch with CUDA support

import subprocess
import sys

print("=" * 70)
print("FIXING PYTORCH CUDA INSTALLATION")
print("=" * 70)

print("\n[STEP 1] Uninstalling CPU-only PyTorch...")
try:
    subprocess.check_call([
        sys.executable, "-m", "pip", "uninstall", 
        "torch", "torchvision", "torchaudio", "-y"
    ])
    print("✓ Successfully uninstalled old PyTorch")
except Exception as e:
    print(f"⚠ Warning: {e}")

print("\n[STEP 2] Installing PyTorch with CUDA 11.8 support...")
print("This may take a few minutes...\n")

try:
    subprocess.check_call([
        sys.executable, "-m", "pip", "install",
        "torch", "torchvision", "torchaudio",
        "--index-url", "https://download.pytorch.org/whl/cu118"
    ])
    print("\n✓ Successfully installed PyTorch with CUDA support")
except Exception as e:
    print(f"\n✗ Error: {e}")
    print("\nPlease run manually:")
    print("pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118")
    sys.exit(1)

print("\n[STEP 3] Verifying CUDA installation...")
try:
    import torch
    print(f"PyTorch version: {torch.__version__}")
    print(f"CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"CUDA version: {torch.version.cuda}")
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print("\n✓ CUDA is working! You can now use --device cuda")
    else:
        print("\n⚠ CUDA still not available. Possible reasons:")
        print("1. Your GPU drivers are not installed")
        print("2. Your GPU doesn't support CUDA")
        print("3. You need to restart your terminal/computer")
        print("\nYou can still use the detector with --device cpu")
except Exception as e:
    print(f"✗ Error verifying: {e}")

print("\n" + "=" * 70)
print("DONE!")
print("=" * 70)
