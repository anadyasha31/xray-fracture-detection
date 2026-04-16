import cv2
import math

def detect_nodes(edge_img, mask=None):
    corners = cv2.goodFeaturesToTrack(
        edge_img,
        maxCorners=150,
        qualityLevel=0.01,
        minDistance=10,
        mask=mask
    )

    nodes = []
    if corners is not None:
        for c in corners:
            x, y = c.ravel()
            nodes.append((int(x), int(y)))

    return nodes


def build_graph(nodes, max_dist=200):
    edges = []
    for i in range(len(nodes)):
        for j in range(i+1, len(nodes)):
            x1, y1 = nodes[i]
            x2, y2 = nodes[j]

            d = math.sqrt((x1-x2)**2 + (y1-y2)**2)

            if d < max_dist:
                edges.append((i, j, d))

    return edges