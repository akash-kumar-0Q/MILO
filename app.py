"""
Web chat interface for MiniGPT.

Run:
    pip install fastapi uvicorn
    python app.py

Then open your browser at:  http://localhost:8000
"""

import os
import torch
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from model import GPT
from tokenizer import CharTokenizer
from config import GPTConfig


# ── Paths ──────────────────────────────────────────────────────────────────────
BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
CKPT_PATH  = os.path.join(BASE_DIR, "checkpoints", "minigpt.pt")
VOCAB_FILE = os.path.join(BASE_DIR, "data", "tokenizer.json")
TMPL_DIR   = os.path.join(BASE_DIR, "templates")

# ── Load model once at startup ─────────────────────────────────────────────────
device = "cuda" if torch.cuda.is_available() else "cpu"

model: GPT = None
tokenizer: CharTokenizer = None
config: GPTConfig = None


def load_model():
    global model, tokenizer, config
    if not os.path.exists(CKPT_PATH):
        raise RuntimeError(
            f"No checkpoint at {CKPT_PATH}. Train first: python train.py"
        )
    model, config = GPT.load(CKPT_PATH, device=device)
    tokenizer = CharTokenizer(vocab_file=VOCAB_FILE)
    print(f"MiniGPT loaded | {model.num_parameters():,} params | device: {device}")


# ── FastAPI app ────────────────────────────────────────────────────────────────
app = FastAPI(title="MiniGPT Chat")


@app.on_event("startup")
def startup_event():
    load_model()


# ── Request / Response schemas ─────────────────────────────────────────────────
class ChatRequest(BaseModel):
    prompt: str
    max_tokens: int = 300
    temperature: float = 0.8
    top_k: int = 200


class ChatResponse(BaseModel):
    response: str
    prompt: str


# ── Routes ─────────────────────────────────────────────────────────────────────

@app.get("/", response_class=HTMLResponse)
def index():
    with open(os.path.join(TMPL_DIR, "index.html"), "r", encoding="utf-8") as f:
        return f.read()


@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest):
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    prompt_ids = tokenizer.encode(req.prompt)
    idx = torch.tensor([prompt_ids], dtype=torch.long, device=device)

    with torch.no_grad():
        out_ids = model.generate(
            idx,
            max_new_tokens=req.max_tokens,
            temperature=req.temperature,
            top_k=req.top_k,
        )

    new_ids = out_ids[0][len(prompt_ids):].tolist()
    response_text = tokenizer.decode(new_ids)

    return ChatResponse(response=response_text, prompt=req.prompt)


@app.get("/health")
def health():
    return {
        "status": "ok",
        "model_loaded": model is not None,
        "device": device,
        "parameters": model.num_parameters() if model else 0,
    }


# ── Entry point ────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=False)
