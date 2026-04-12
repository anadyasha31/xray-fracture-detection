import sys
from src.preprocessing import load_xray, detect_edges
from src.graph_builder import detect_nodes, build_graph
from src.mst_algorithm import kruskal
from src.visualization import show_nodes, show_mst
from src.fracture_detection import (
    remove_weak_edges,
    build_adj_graph,
    find_components,
    detect_fracture,
    visualize_result,
)

# Accept image path from command line or default
image_path = sys.argv[1] if len(sys.argv) > 1 else "data/image.png"

print(f"Loading image: {image_path}")

image = load_xray(image_path)
edges_img = detect_edges(image)
nodes = detect_nodes(edges_img)
edges = build_graph(nodes)

print("Nodes detected:", len(nodes))
print("Edges created:", len(edges))

mst = kruskal(nodes, edges)
print("MST edges:", len(mst))

show_nodes(image, nodes)
show_mst(image, nodes, mst)

# Fracture Detection
THRESHOLD = 50

filtered_edges = remove_weak_edges(mst, THRESHOLD)
graph = build_adj_graph(len(nodes), filtered_edges)
components = find_components(len(nodes), graph)
is_fracture, confidence, num_fragments = detect_fracture(components, nodes)

print(f"Fragments: {num_fragments}")
print(f"Confidence: {confidence}%")

if is_fracture:
    print("Result: FRACTURE DETECTED")
else:
    print("Result: No fracture detected")

# Visualization
import matplotlib.pyplot as plt

result_img = visualize_result(image, nodes, mst, components, THRESHOLD)

plt.figure(figsize=(6, 6))
plt.imshow(result_img)
plt.title("Fracture Detection Result")
plt.axis("off")
plt.show()
