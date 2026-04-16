import sys
import cv2
import matplotlib.pyplot as plt

from src.preprocessing import detect_edges, get_bone_mask
from src.graph_builder import detect_nodes, build_graph
from src.mst_algorithm import kruskal
from src.fracture_detection import (
    remove_weak_edges,
    build_adj_graph,
    find_components,
    detect_fracture,
)
from src.visualization import visualize_result


# -------------------------
# Load image
# -------------------------
image_path = sys.argv[1] if len(sys.argv) > 1 else "data/image.png"

print(f"Loading image: {image_path}")

image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)

if image is None:
    print(f"Failed to load {image_path}")
    sys.exit(1)


# -------------------------
# Preprocessing
# -------------------------
bone_mask = get_bone_mask(image)
edges_img = detect_edges(image)


# -------------------------
# Graph construction
# -------------------------
nodes = detect_nodes(edges_img, mask=bone_mask)
edges = build_graph(nodes)

print("Nodes detected:", len(nodes))
print("Edges created:", len(edges))


# -------------------------
# MST
# -------------------------
mst = kruskal(nodes, edges)
print("MST edges:", len(mst))


# -------------------------
# Remove weak edges
# -------------------------
pruned_edges = remove_weak_edges(mst)


# -------------------------
# Graph components
# -------------------------
graph = build_adj_graph(len(nodes), pruned_edges)
components = find_components(len(nodes), graph)


# -------------------------
# Fracture detection
# -------------------------
is_fracture, confidence, num_fragments, target_edge =detect_fracture(components, mst, nodes, image)

print(f"Fragments: {num_fragments}")
print(f"Confidence: {confidence}%")

if is_fracture:
    print("Result: FRACTURE DETECTED")
else:
    print("Result: No fracture detected")


# -------------------------
# Visualization
# -------------------------
result_img = visualize_result(
    image,
    nodes,
    mst,
    target_edge,
    is_fracture
)


plt.figure(figsize=(6, 6))
plt.imshow(result_img)
plt.title("Fracture Detection Result")
plt.axis("off")
plt.show()