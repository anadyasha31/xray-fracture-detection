import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import base64
import cv2
import numpy as np
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse

from src.preprocessing import load_xray_from_bytes, detect_edges
from src.graph_builder import detect_nodes, build_graph
from src.mst_algorithm import kruskal
from src.fracture_detection import (
    remove_weak_edges,
    build_adj_graph,
    find_components,
    detect_fracture,
    visualize_result,
)
from src.visualization import render_nodes, render_mst

app = FastAPI(title="X-Ray Fracture Detection API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

app.mount("/static", StaticFiles(directory="static"), name="static")


@app.get("/")
def serve_frontend():
    return FileResponse("static/index.html")


def encode_img(img_rgb):
    """Convert RGB numpy array to base64 PNG string."""
    bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
    _, buf = cv2.imencode(".png", bgr)
    return base64.b64encode(buf).decode("utf-8")


def auto_threshold(mst):
    """
    Automatically pick a fracture threshold based on MST edge weight distribution.
    Uses mean + 0.5 * std so genuine long/weak edges stand out as fracture gaps.
    """
    if not mst:
        return 80
    weights = [w for _, _, w in mst]
    mean = np.mean(weights)
    std  = np.std(weights)
    threshold = mean + 0.5 * std
    return float(threshold)


@app.post("/detect")
async def detect(file: UploadFile = File(...)):
    if not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="File must be an image.")

    file_bytes = await file.read()

    try:
        # ── Pipeline ────────────────────────────────────────
        image     = load_xray_from_bytes(file_bytes)
        edges_img = detect_edges(image)
        nodes     = detect_nodes(edges_img)

        if len(nodes) < 2:
            raise HTTPException(
                status_code=422,
                detail="Not enough features detected. Please upload a clearer X-ray."
            )

        edges = build_graph(nodes)
        mst   = kruskal(nodes, edges)

        # Auto-tune threshold from MST weight distribution
        THRESHOLD = auto_threshold(mst)

        filtered_edges = remove_weak_edges(mst, THRESHOLD)
        graph          = build_adj_graph(len(nodes), filtered_edges)
        components     = find_components(len(nodes), graph)
        is_fracture, confidence, num_fragments = detect_fracture(components, nodes)

        # ── Generate all 3 visualizations ───────────────────
        img_nodes  = render_nodes(image, nodes)           # Image 1: detected nodes
        img_mst    = render_mst(image, nodes, mst)        # Image 2: graph MST
        img_result = visualize_result(                     # Image 3: fracture result
            image, nodes, mst, components, THRESHOLD
        )

        return {
            "fracture_detected": is_fracture,
            "confidence":        round(confidence, 1),
            "fragments":         num_fragments,
            "nodes_detected":    len(nodes),
            "mst_edges":         len(mst),
            "threshold":         round(THRESHOLD, 1),
            "nodes_image":       encode_img(img_nodes),
            "mst_image":         encode_img(img_mst),
            "result_image":      encode_img(img_result),
        }

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Processing error: {str(e)}")
