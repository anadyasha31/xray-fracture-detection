import cv2
import numpy as np


def load_xray_from_bytes(file_bytes: bytes):
    """Load an X-ray image from raw bytes (for FastAPI uploads)."""
    nparr = np.frombuffer(file_bytes, np.uint8)
    image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

    if image is None:
        raise Exception("Could not decode image. Please upload a valid image file.")

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # Apply CLAHE for better contrast on X-rays
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(gray)

    return enhanced


def load_xray(path: str):
    """Load an X-ray image from a file path."""
    image = cv2.imread(path)

    if image is None:
        raise Exception("Image not found at path: " + path)

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(gray)

    return enhanced


def detect_edges(image):
    """Apply Canny edge detection."""
    edges = cv2.Canny(image, 50, 150)
    return edges
