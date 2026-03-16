from src.preprocessing import load_xray, detect_edges
from src.graph_builder import detect_nodes, build_graph
from src.mst_algorithm import kruskal
from src.visualization import show_nodes, show_mst


image_path = "data/image.png"


# PERSON 1
image = load_xray(image_path)

edges_img = detect_edges(image)

nodes = detect_nodes(edges_img)

edges = build_graph(nodes)

print("Nodes detected:", len(nodes))
print("Edges created:", len(edges))


# PERSON 2
mst = kruskal(nodes, edges)

print("MST edges:", len(mst))


show_nodes(image, nodes)

show_mst(image, nodes, mst)
