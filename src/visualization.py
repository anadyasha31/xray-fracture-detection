import cv2
import matplotlib.pyplot as plt


# ── CLI display functions (used by main.py) ─────────────────

def show_nodes(image, nodes):
    img = render_nodes(image, nodes)
    plt.imshow(img)
    plt.title("Detected Nodes")
    plt.axis("off")
    plt.show()


def show_mst(image, nodes, mst):
    img = render_mst(image, nodes, mst)
    plt.imshow(img)
    plt.title("Graph MST")
    plt.axis("off")
    plt.show()


# ── Render functions (return arrays, used by api.py) ─────────

def render_nodes(image, nodes):
    """Draw detected corner nodes on image. Returns RGB array."""
    img = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
    for x, y in nodes:
        cv2.circle(img, (x, y), 6, (0, 255, 0), -1)
        cv2.circle(img, (x, y), 7, (0, 180, 0), 1)
    return img


def render_mst(image, nodes, mst):
    """Draw MST edges and nodes on image. Returns RGB array."""
    img = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
    for u, v, _ in mst:
        x1, y1 = nodes[u]
        x2, y2 = nodes[v]
        cv2.line(img, (x1, y1), (x2, y2), (255, 50, 50), 2)
    for x, y in nodes:
        cv2.circle(img, (x, y), 5, (0, 255, 0), -1)
    return img
