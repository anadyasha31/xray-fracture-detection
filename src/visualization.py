import cv2
import matplotlib.pyplot as plt


def show_nodes(image, nodes):

    img = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)

    for x, y in nodes:
        cv2.circle(img, (x,y), 4, (0,255,0), -1)

    plt.imshow(img)
    plt.title("Detected Nodes")
    plt.axis("off")
    plt.show()


def show_mst(image, nodes, mst):

    img = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)

    for x, y in nodes:
        cv2.circle(img, (x,y), 4, (0,255,0), -1)

    for u, v, _ in mst:

        x1, y1 = nodes[u]
        x2, y2 = nodes[v]

        cv2.line(img, (x1,y1), (x2,y2), (255,0,0), 2)

    plt.imshow(img)
    plt.title("Graph MST")
    plt.axis("off")
    plt.show()
