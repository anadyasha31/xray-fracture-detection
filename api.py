import base64
import cv2

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from src.preprocessing import load_xray_from_bytes, detect_edges, get_bone_mask
from src.graph_builder import detect_nodes, build_graph
from src.mst_algorithm import kruskal
from src.fracture_detection import (
    remove_weak_edges,
    build_adj_graph,
    find_components,
    detect_fracture,
)
from src.visualization import render_nodes, render_mst, visualize_result


app = FastAPI()

app.mount("/static", StaticFiles(directory="static"), name="static")


# -------------------------
# Serve frontend
# -------------------------
@app.get("/")
def home():
    return FileResponse("static/index.html")


# -------------------------
# Convert image to base64
# -------------------------
def encode_img(img):
    _, buffer = cv2.imencode(".png", img)
    return base64.b64encode(buffer).decode("utf-8")


# -------------------------
# MAIN API
# -------------------------
@app.post("/detect")
async def detect(file: UploadFile = File(...)):

    # Validate input
    if not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Upload an image file")

    file_bytes = await file.read()

    # -------------------------
    # Pipeline
    # -------------------------
    image = load_xray_from_bytes(file_bytes)

    edges = detect_edges(image)
    bone_mask = get_bone_mask(image)

    nodes = detect_nodes(edges, mask=bone_mask)
    edges_graph = build_graph(nodes)

    mst = kruskal(nodes, edges_graph)

    # Remove weak edges
    pruned_edges = remove_weak_edges(mst)

    # Build graph + components
    graph = build_adj_graph(len(nodes), pruned_edges)
    components = find_components(len(nodes), graph)

    # -------------------------
    # FRACTURE DETECTION
    # -------------------------
    is_fracture, confidence, fragments, target_edge = detect_fracture(components, mst, nodes, image)

    # -------------------------
    # Visualization
    # -------------------------
    img_nodes = render_nodes(image, nodes)
    img_mst = render_mst(image, nodes, mst)
    img_result = visualize_result(
        image,
        nodes,
        mst,
        target_edge,
        is_fracture
    )

    # -------------------------
    # RESPONSE (JSON SAFE)
    # -------------------------
    return {
        "fracture_detected": bool(is_fracture),
        "confidence": float(confidence),
        "fragments": int(fragments),
        "nodes_detected": int(len(nodes)),
        "mst_edges": int(len(mst)),

        "nodes_image": encode_img(img_nodes),
        "mst_image": encode_img(img_mst),
        "result_image": encode_img(img_result),
    }
    