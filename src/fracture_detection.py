from collections import defaultdict
import numpy as np


# -----------------------------
# Remove weakest edges
# -----------------------------
def remove_weak_edges(mst):
    k = max(2, len(mst)//10)
    mst_sorted = sorted(mst, key=lambda x: x[2], reverse=True)
    return mst_sorted[k:]


# -----------------------------
# Build adjacency graph
# -----------------------------
def build_adj_graph(n, edges):
    g = defaultdict(list)
    for u, v, _ in edges:
        g[u].append(v)
        g[v].append(u)
    return g


# -----------------------------
# Find connected components
# -----------------------------
def find_components(n, graph):
    visited = set()
    comps = []

    def dfs(x, comp):
        visited.add(x)
        comp.append(x)
        for nb in graph[x]:
            if nb not in visited:
                dfs(nb, comp)

    for i in range(n):
        if i not in visited:
            comp = []
            dfs(i, comp)
            comps.append(comp)

    return comps


# -----------------------------
# 🔥 FIXED EDGE SELECTION
# -----------------------------
def get_best_edge(mst, nodes, image):

    h, w = image.shape

    best_edge = None
    best_score = -1

    for (u, v, weight) in mst:

        x1, y1 = nodes[u]
        x2, y2 = nodes[v]

        cx = (x1 + x2) / 2
        cy = (y1 + y2) / 2

        # distance from center
        center_dist = abs(cx - w/2) + abs(cy - h/2)

        # avoid edges near image borders
        border_penalty = 0
        if cx < 40 or cx > w - 40:
            border_penalty += 100
        if cy < 40 or cy > h - 40:
            border_penalty += 100

        # final score
        score = weight - 0.6 * center_dist - border_penalty

        if score > best_score:
            best_score = score
            best_edge = (u, v, weight)

    return best_edge


# -----------------------------
# 🔥 Intensity-based crack detection
# -----------------------------
def detect_crack_by_intensity(image, mst, nodes):

    scores = []

    for (u, v, dist) in mst:

        x1, y1 = nodes[u]
        x2, y2 = nodes[v]

        length = int(np.hypot(x2 - x1, y2 - y1))
        if length < 5:
            continue

        xs = np.linspace(x1, x2, length).astype(int)
        ys = np.linspace(y1, y2, length).astype(int)

        # clamp to image bounds
        xs = np.clip(xs, 0, image.shape[1] - 1)
        ys = np.clip(ys, 0, image.shape[0] - 1)

        profile = image[ys, xs]

        valley = np.max(profile) - np.min(profile)
        score = valley / (dist + 1)

        scores.append(score)

    if len(scores) == 0:
        return False

    max_score = max(scores)
    mean_score = np.mean(scores)

    return max_score > 2.0 * mean_score


# -----------------------------
# FINAL FRACTURE DETECTION
# -----------------------------
def detect_fracture(components, mst, nodes, image):

    # remove tiny noise components
    valid_comps = [c for c in components if len(c) > 4]

    is_split = len(valid_comps) > 1

    # MST weight stats
    weights = [w for _, _, w in mst]

    if len(weights) == 0:
        return False, 0, 1, None

    max_w = max(weights)
    mean_w = np.mean(weights)

    is_gap = max_w > 2.8 * mean_w

    # 🔥 crack detection
    is_crack = detect_crack_by_intensity(image, mst, nodes)

    # -----------------------------
    # FINAL DECISION
    # -----------------------------
    is_fracture = False

    if is_split and is_gap:
        is_fracture = True

    elif is_crack:
        is_fracture = True

    # -----------------------------
    # CONFIDENCE
    # -----------------------------
    if is_fracture:
        confidence = 85 if (is_split and is_gap) else 70
    else:
        confidence = 0

    # 🔥 FIXED EDGE SELECTION HERE
    target_edge = get_best_edge(mst, nodes, image) if is_fracture else None

    return is_fracture, confidence, len(valid_comps), target_edge