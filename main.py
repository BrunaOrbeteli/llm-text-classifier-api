from fastapi import FastAPI
from pydantic import BaseModel
from transformers import pipeline

app = FastAPI(title="LLM Text Classifier API")

classifier = pipeline("sentiment-analysis", model="distilbert-base-uncased-finetuned-sst-2-english")


class TextIn(BaseModel):
    text: str


class PredictionOut(BaseModel):
    label: str
    score: float


@app.post("/predict", response_model=PredictionOut)
def predict(payload: TextIn):
    result = classifier(payload.text)[0]
    return PredictionOut(label=result["label"], score=float(result["score"]))


@app.get("/health")
def health():
    return {"status": "ok"}
