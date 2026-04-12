from collections import defaultdict
import cv2
import random


# -----------------------------------
# STEP 1: Remove weak edges
# -----------------------------------

def remove_weak_edges(mst, threshold=80):
    """Keep only edges with weight below threshold (strong/close connections)."""
    strong_edges = []

    for u, v, w in mst:
        if w < threshold:
            strong_edges.append((u, v))

    return strong_edges


# -----------------------------------
# STEP 2: Build adjacency graph
# -----------------------------------

def build_adj_graph(n, edges):
    """Build adjacency list from edge list."""
    graph = defaultdict(list)

    for u, v in edges:
        graph[u].append(v)
        graph[v].append(u)

    return graph


# -----------------------------------
# STEP 3: Find connected components (iterative DFS — no recursion limit risk)
# -----------------------------------

def find_components(n, graph):
    """Find all connected components using iterative DFS."""
    visited = set()
    components = []

    for i in range(n):
        if i not in visited:
            comp = []
            stack = [i]

            while stack:
                node = stack.pop()

                if node in visited:
                    continue

                visited.add(node)
                comp.append(node)

                for nei in graph[node]:
                    if nei not in visited:
                        stack.append(nei)

            components.append(comp)

    return components


# -----------------------------------
# STEP 4: Detect fracture + confidence
# -----------------------------------

def detect_fracture(components, nodes):
    """
    Returns (is_fracture: bool, confidence: float 0-100, fragments: int)
    More fragments and smaller fragment sizes → higher confidence of fracture.
    """
    num_fragments = len(components)

    if num_fragments <= 1:
        return False, 0.0, num_fragments

    # Confidence based on fragment count and distribution
    total_nodes = len(nodes)
    score = min(100.0, ((num_fragments - 1) / max(1, total_nodes)) * 1000)
    score = round(score, 1)

    return True, score, num_fragments


# -----------------------------------
# STEP 5: Render result image
# -----------------------------------

def visualize_result(image, nodes, mst, components, threshold=80):
    """Draw nodes (colored by fragment) and weak MST edges (fracture lines) on image."""

    img = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)

    # Assign a distinct color per fragment
    random.seed(42)
    colors = []
    for _ in range(len(components)):
        colors.append((
            random.randint(50, 255),
            random.randint(50, 255),
            random.randint(50, 255)
        ))

    # Draw nodes colored by their fragment
    node_to_color = {}
    for i, comp in enumerate(components):
        for node_index in comp:
            node_to_color[node_index] = colors[i]

    for idx, (x, y) in enumerate(nodes):
        color = node_to_color.get(idx, (0, 255, 0))
        cv2.circle(img, (x, y), 5, color, -1)

    # Draw weak/fracture edges in red
    for u, v, w in mst:
        if w >= threshold:
            x1, y1 = nodes[u]
            x2, y2 = nodes[v]
            cv2.line(img, (x1, y1), (x2, y2), (255, 50, 50), 3)

    return img
