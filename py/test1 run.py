

print("hello")
import sys
print("你的python版本为",sys.version)
try:
    import cv2
    print("OpenCV已经安装好")
except ImportError:
    print("NO")
