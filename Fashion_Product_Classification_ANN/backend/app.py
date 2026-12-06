from pathlib import Path
import io, json
import numpy as np
from PIL import Image
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from tensorflow.keras.models import load_model

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "fashion_ann.keras"
METRICS_PATH = ROOT / "models" / "metrics.json"
LABELS = ["T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
          "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"]

app = FastAPI(title="Fashion Product Classification using ANN",
              description="Classifies Fashion-MNIST clothing images with a dense ANN.")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"],
                   allow_headers=["*"])
model = None

@app.on_event("startup")
def load_trained_model():
    global model
    if MODEL_PATH.exists():
        model = load_model(MODEL_PATH)

@app.get("/api/health")
def health():
    return {"status": "ok", "model_loaded": model is not None,
            "message": "Train the model with `python train.py` if model_loaded is false."}

@app.get("/api/metrics")
def metrics():
    if not METRICS_PATH.exists():
        return {"available": False}
    return {"available": True, **json.loads(METRICS_PATH.read_text())}

@app.post("/api/predict")
async def predict(file: UploadFile = File(...)):
    global model
    if model is None:
        raise HTTPException(status_code=503, detail="Model not found. Run `python train.py` first.")
    if file.content_type not in ("image/png", "image/jpeg", "image/jpg", "image/webp"):
        raise HTTPException(status_code=400, detail="Please upload a PNG, JPG or WEBP image.")
    try:
        raw = await file.read()
        image = Image.open(io.BytesIO(raw)).convert("L").resize((28, 28))
        arr = np.asarray(image, dtype="float32") / 255.0
        # Fashion-MNIST has dark background and light foreground.
        # Auto-invert common white-background product photos.
        if arr.mean() > 0.5:
            arr = 1.0 - arr
        prediction = model.predict(arr.reshape(1, 784), verbose=0)[0]
        order = np.argsort(prediction)[::-1][:3]
        return {
            "prediction": LABELS[int(order[0])],
            "confidence": round(float(prediction[order[0]]) * 100, 2),
            "top_predictions": [
                {"label": LABELS[int(i)], "confidence": round(float(prediction[i]) * 100, 2)}
                for i in order
            ],
            "note": "This demo is trained on 28x28 grayscale Fashion-MNIST images; real product photos may differ."
        }
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Could not process image: {exc}")

app.mount("/", StaticFiles(directory=ROOT / "frontend", html=True), name="frontend")
