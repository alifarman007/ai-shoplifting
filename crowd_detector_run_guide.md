Usage:
# Basic usage (should give you good FPS now)
python crowd_detector_optimized.py --source "rtsp://admin:123456@172.16.9.101:554/stream1" --device cuda --display

# If you want even faster (smaller processing resolution)
python crowd_detector_optimized.py --source "rtsp://admin:123456@172.16.9.101:554/stream1" --device cuda --display --process-width 640 --process-height 360

# Custom display window size (default is 1280 wide)
python crowd_detector_optimized.py --source "rtsp://admin:123456@172.16.9.101:554/stream1" --device cuda --display --display-width 1920

# Skip every other frame for even faster processing
python crowd_detector_optimized.py --source "rtsp://admin:123456@172.16.9.101:554/stream1" --device cuda --display --skip-frames 1