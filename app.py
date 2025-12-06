# app.py
from fastapi import FastAPI, File, UploadFile, Request
from fastapi.responses import JSONResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from fastapi.middleware.cors import CORSMiddleware
from ultralytics import YOLO
import uvicorn
import numpy as np
import cv2
import torch
import logging

# Configure basic logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("vehicle-detector")

app = FastAPI(title="Vehicle Detection Web App")

# Mount static files BEFORE defining routes
app.mount("/static", StaticFiles(directory="static"), name="static")
templates = Jinja2Templates(directory="templates")

# CORS - adjust origins for production
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # change this to specific origins in production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Decide device: use GPU if available, otherwise CPU
DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"

# Load pretrained YOLOv8 model
MODEL_NAME = "yolov8n.pt"  # change to yolov8m.pt / yolov8l.pt for higher accuracy
model = YOLO(MODEL_NAME)

# Filter to vehicle classes
VEHICLE_CLASS_NAMES = {"car", "truck", "bus", "motorcycle"}


def read_imagefile(file_bytes: bytes):
    """
    Decode image bytes to an RGB numpy array suitable for the model.
    """
    arr = np.frombuffer(file_bytes, np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("Failed to decode image")
    # convert BGR -> RGB for Ultralytics
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    return img


@app.get("/", response_class=HTMLResponse)
async def index(request: Request):
    """Render the main page."""
    return templates.TemplateResponse("index.html", {"request": request})


@app.post("/detect")
async def detect(file: UploadFile = File(...), conf_threshold: float = 0.25):
    """
    Accepts an uploaded image and returns vehicle detections.

    Response JSON:
    {
      "detections": [ {xmin,ymin,xmax,ymax,score,class_id,class_name}, ... ],
      "meta": {"width": ..., "height": ...}
    }
    """
    # Read image
    try:
        file_bytes = await file.read()
        img = read_imagefile(file_bytes)
    except Exception as e:
        logger.exception("Failed to read/parse uploaded image")
        return JSONResponse(status_code=400, content={"error": f"bad image: {e}"})

    # Run inference
    try:
        results = model.predict(source=[img], imgsz=640, conf=conf_threshold, device=DEVICE)
    except Exception as e:
        logger.exception("Model prediction failed")
        return JSONResponse(status_code=500, content={"error": f"model inference failed: {e}"})

    # Process results
    try:
        res0 = results[0]
        detections = []

        if hasattr(res0, "boxes") and res0.boxes is not None:
            boxes = res0.boxes.xyxy.cpu().numpy() if hasattr(res0.boxes, "xyxy") else []
            scores = res0.boxes.conf.cpu().numpy() if hasattr(res0.boxes, "conf") else []
            classes = res0.boxes.cls.cpu().numpy().astype(int) if hasattr(res0.boxes, "cls") else []

            for (xyxy, score, cls) in zip(boxes, scores, classes):
                cls_name = model.names.get(int(cls), str(int(cls)))
                # Only include vehicle classes
                if cls_name not in VEHICLE_CLASS_NAMES:
                    continue
                xmin, ymin, xmax, ymax = map(float, xyxy)
                detections.append({
                    "xmin": xmin,
                    "ymin": ymin,
                    "xmax": xmax,
                    "ymax": ymax,
                    "score": float(score),
                    "class_id": int(cls),
                    "class_name": cls_name,
                })

        height, width = int(img.shape[0]), int(img.shape[1])
        logger.info(f"Detected {len(detections)} vehicles in image ({width}x{height})")
        
        return {"detections": detections, "meta": {"width": width, "height": height}}

    except Exception as e:
        logger.exception("Failed to parse model results")
        return JSONResponse(status_code=500, content={"error": f"failed to parse results: {e}"})


@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {
        "status": "online",
        "device": DEVICE,
        "model": MODEL_NAME
    }


if __name__ == "__main__":
    logger.info("=" * 60)
    logger.info("🚗 VEHICLE DETECTION SYSTEM STARTING")
    logger.info("=" * 60)
    logger.info(f"📍 Frontend URL: http://localhost:8000")
    logger.info(f"💻 Device: {DEVICE}")
    logger.info(f"🤖 Model: {MODEL_NAME}")
    logger.info("=" * 60)
    
    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=True)