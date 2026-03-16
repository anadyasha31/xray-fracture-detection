import cv2

def load_xray(path):

    image = cv2.imread(path)

    if image is None:
        raise Exception("Image not found")

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    return gray


def detect_edges(image):

    edges = cv2.Canny(image, 50, 150)

    return edges
