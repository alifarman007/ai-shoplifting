"""
Setup Verification Script
Tests if all dependencies and models are properly installed
"""

import sys

def test_python_version():
    """Check Python version"""
    print("=" * 50)
    print("1. Testing Python Version...")
    version = sys.version_info
    print(f"   Python {version.major}.{version.minor}.{version.micro}")
    if version.major == 3 and version.minor >= 8:
        print("   ✓ Python version OK")
        return True
    else:
        print("   ✗ Python 3.8+ required")
        return False

def test_torch():
    """Check PyTorch installation"""
    print("\n" + "=" * 50)
    print("2. Testing PyTorch...")
    try:
        import torch
        print(f"   PyTorch version: {torch.__version__}")
        print(f"   CUDA available: {torch.cuda.is_available()}")
        if torch.cuda.is_available():
            print(f"   CUDA version: {torch.version.cuda}")
            print(f"   GPU: {torch.cuda.get_device_name(0)}")
            print(f"   GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")
        print("   ✓ PyTorch OK")
        return True
    except ImportError as e:
        print(f"   ✗ PyTorch not installed: {e}")
        return False

def test_opencv():
    """Check OpenCV installation"""
    print("\n" + "=" * 50)
    print("3. Testing OpenCV...")
    try:
        import cv2
        print(f"   OpenCV version: {cv2.__version__}")
        print("   ✓ OpenCV OK")
        return True
    except ImportError as e:
        print(f"   ✗ OpenCV not installed: {e}")
        return False

def test_ultralytics():
    """Check Ultralytics installation"""
    print("\n" + "=" * 50)
    print("4. Testing Ultralytics...")
    try:
        from ultralytics import YOLO
        import ultralytics
        print(f"   Ultralytics version: {ultralytics.__version__}")
        print("   ✓ Ultralytics OK")
        return True
    except ImportError as e:
        print(f"   ✗ Ultralytics not installed: {e}")
        return False

def test_numpy():
    """Check NumPy installation"""
    print("\n" + "=" * 50)
    print("5. Testing NumPy...")
    try:
        import numpy as np
        print(f"   NumPy version: {np.__version__}")
        print("   ✓ NumPy OK")
        return True
    except ImportError as e:
        print(f"   ✗ NumPy not installed: {e}")
        return False

def test_yolo_models():
    """Check if YOLO models can be loaded"""
    print("\n" + "=" * 50)
    print("6. Testing YOLO Models...")
    try:
        from ultralytics import YOLO
        import torch
        
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        print(f"   Using device: {device}")
        
        # Test pose model
        print("   Downloading/Loading yolo11m-pose.pt...")
        pose_model = YOLO("yolo11m-pose.pt")
        print("   ✓ Pose model loaded")
        
        # Test object detection model
        print("   Downloading/Loading yolo11m.pt...")
        object_model = YOLO("yolo11m.pt")
        print("   ✓ Object detection model loaded")
        
        return True
    except Exception as e:
        print(f"   ✗ Error loading models: {e}")
        return False

def test_webcam():
    """Check if webcam is accessible"""
    print("\n" + "=" * 50)
    print("7. Testing Webcam Access...")
    try:
        import cv2
        cap = cv2.VideoCapture(0)
        if cap.isOpened():
            ret, frame = cap.read()
            if ret:
                print(f"   Webcam resolution: {frame.shape[1]}x{frame.shape[0]}")
                print("   ✓ Webcam accessible")
                cap.release()
                return True
            else:
                print("   ⚠ Webcam opened but cannot read frames")
                cap.release()
                return False
        else:
            print("   ⚠ Webcam not accessible (might be in use or not available)")
            return False
    except Exception as e:
        print(f"   ⚠ Error accessing webcam: {e}")
        return False

def main():
    """Run all tests"""
    print("\n" + "=" * 50)
    print("SHOPLIFTING DETECTOR - SETUP VERIFICATION")
    print("=" * 50)
    
    results = []
    
    # Run tests
    results.append(("Python", test_python_version()))
    results.append(("PyTorch", test_torch()))
    results.append(("OpenCV", test_opencv()))
    results.append(("Ultralytics", test_ultralytics()))
    results.append(("NumPy", test_numpy()))
    results.append(("YOLO Models", test_yolo_models()))
    results.append(("Webcam", test_webcam()))
    
    # Summary
    print("\n" + "=" * 50)
    print("SUMMARY")
    print("=" * 50)
    
    for name, passed in results:
        status = "✓ PASS" if passed else "✗ FAIL"
        print(f"{name:20s} : {status}")
    
    passed_count = sum(1 for _, passed in results if passed)
    total_count = len(results)
    
    print("\n" + "=" * 50)
    print(f"Tests Passed: {passed_count}/{total_count}")
    
    if passed_count == total_count:
        print("\n✓ All tests passed! System is ready.")
        print("\nYou can now run:")
        print("  python shoplifting_detector.py --source 0 --device cuda --display")
    elif passed_count >= total_count - 1 and not results[-1][1]:  # Only webcam failed
        print("\n⚠ Almost ready! Only webcam test failed.")
        print("You can still test with video files:")
        print("  python shoplifting_detector.py --source video.mp4 --device cuda --display")
    else:
        print("\n✗ Some tests failed. Please install missing dependencies:")
        print("\nInstall command:")
        print("  pip install torch torchvision opencv-python ultralytics numpy")
    
    print("=" * 50 + "\n")

if __name__ == "__main__":
    main()
