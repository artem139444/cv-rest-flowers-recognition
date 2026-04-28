from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import JSONResponse
import io
from model import load_model, predict

app = FastAPI(title="Flowers Recognition Service")

# Загрузка модели при старте
model_path = "flowers_recognition_classifier.pth"
model, transform, class_names = load_model(model_path)

@app.get("/health")
def health_check():
    return {"status": "ok"}

@app.post("/predict")
async def predict_image(file: UploadFile = File(...)):
    if not file.content_type.startswith('image/'):
        raise HTTPException(status_code=400, detail="File must be an image")
    if file.size > 5 * 1024 * 1024:  # 5MB
        raise HTTPException(status_code=400, detail="File too large")
    
    contents = await file.read()
    try:
        predicted_class, max_prob, all_probs = predict(model, transform, io.BytesIO(contents), class_names)
        return JSONResponse(content={
            "class": predicted_class,
            "probability": max_prob,
            "all_classes": all_probs
        })
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction error: {str(e)}")