# Core libraries for computer vision
import cv2  # OpenCV - the main computer vision library
import numpy as np  # Numerical operations on arrays/images

# Libraries for display in Jupyter Notebook
from PIL import Image, ImageDraw, ImageFont  # Python Imaging Library
from IPython.display import display, clear_output
import IPython.display

print("All libraries imported successfully!")
print(f"OpenCV version: {cv2.__version__}")


def apply_clahe(img, clip_limit=2.0, tile_size=(8, 8)):
    """Apply CLAHE for adaptive contrast enhancement."""
    # Convert to LAB color space
    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)

    # Apply CLAHE to L channel
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_size)
    l_enhanced = clahe.apply(l)

    # Merge back
    lab_enhanced = cv2.merge((l_enhanced, a, b))
    return cv2.cvtColor(lab_enhanced, cv2.COLOR_LAB2BGR)
kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
def apply_median_blur(frame, ksize=5):
    """Apply median blur to remove salt-and-pepper noise."""
    return cv2.medianBlur(frame, ksize)
def apply_bilateral_filter(frame, d=9, sigma_color=75, sigma_space=75):
    """Apply bilateral filter to smooth while preserving edges."""
    return cv2.bilateralFilter(frame, d, sigma_color, sigma_space)
def apply_gaussian_blur(frame, ksize=5):
    """Apply Gaussian blur to reduce noise."""
    return cv2.GaussianBlur(frame, (ksize, ksize), 0)
import time
video_path="/Users/sahanakamdar/Desktop/mrt/IP_ASSIGNMENT/Assignment 4 - Classical CV/Mallet_videos/IMG_9105.MOV"
cap = cv2.VideoCapture(video_path)
if not cap.isOpened():
        print("Error: Could not open video file")
        

source_fps = cap.get(cv2.CAP_PROP_FPS) 
wait_time = 1.0 / max(1e-6, source_fps)

frame_count = 0
try:
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            frame=  cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            clahe_result = apply_clahe(frame)
            hsv_img = cv2.cvtColor(clahe_result, cv2.COLOR_BGR2HSV)
            h,s,v=cv2.split(hsv_img)
            bilateral = apply_bilateral_filter(v)
            adaptive = cv2.adaptiveThreshold(bilateral, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY, 11, 2)
            gaussian = apply_gaussian_blur(adaptive, ksize=11)
            
            _, binary_mask = cv2.threshold(
    gaussian, 0, 255,
    cv2.THRESH_BINARY + cv2.THRESH_OTSU
) 
            masked_output = cv2.bitwise_and(
    frame,
    frame,
    mask=binary_mask
)


            eroded=cv2.erode(masked_output, kernel, iterations=1)
            closed=cv2.dilate(eroded, kernel, iterations=2)
            eroded2=cv2.erode(closed, kernel, iterations=3)
            hsv = cv2.cvtColor(eroded2, cv2.COLOR_BGR2HSV)

            # ---- Mallet colour range (yellow / orange wood) ----
            lower = np.array([18, 120, 140])
            upper = np.array([32, 255, 255])
            # Create mask
            mask = cv2.inRange(hsv, lower, upper)

            # Apply mask
            mallet_only = cv2.bitwise_and(eroded2, eroded2, mask=mask)




            cv2.imshow("Masked Output", cv2.cvtColor(eroded2, cv2.COLOR_RGB2BGR))

            if cv2.waitKey(int(wait_time * 1000)) & 0xFF == ord('q'):
              break

            frame_count += 1
            time.sleep(wait_time)
finally:
              cap.release()
cv2.destroyAllWindows()
print(f"Played {frame_count} frame(s) from {video_path}")