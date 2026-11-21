"""
LightTSE-PECA v4 — FastAPI backend
====================================
Endpoints
---------
  GET  /health          → {"status": "ok", "model_loaded": bool, "device": str}
  POST /extract         → JSON {audio_url, filename, processing_time}
                          multipart fields: mixture (audio file), reference (required)

The model checkpoint is loaded once at startup.
Set CHECKPOINT_PATH in .env (or as an env var) to point at your best_model.pt.
"""

import os
import time
import uuid
import logging
from pathlib import Path

import torch
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from contextlib import asynccontextmanager
from dotenv import load_dotenv

load_dotenv()

from inference import load_model, run_extraction

# ─── Config ──────────────────────────────────────────────────────────────────

CHECKPOINT_PATH = os.getenv("CHECKPOINT_PATH", "best_model.pt")
OUTPUT_DIR      = Path(os.getenv("OUTPUT_DIR", "outputs"))
OUTPUT_DIR.mkdir(exist_ok=True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s  %(levelname)s  %(message)s")
log = logging.getLogger("lighttse")

# ─── App lifecycle ───────────────────────────────────────────────────────────

model = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global model
    ckpt = Path(CHECKPOINT_PATH)
    if ckpt.exists():
        log.info(f"Loading checkpoint: {ckpt}")
        model = load_model(ckpt, DEVICE)
        log.info(f"Model loaded — {model.param_count():,} params · device: {DEVICE}")
    else:
        log.warning(
            f"Checkpoint not found at '{ckpt}'. "
            "Set CHECKPOINT_PATH in .env to load the model. "
            "/extract will return 503 until a checkpoint is provided."
        )
    yield
    model = None


app = FastAPI(
    title="LightTSE-PECA API",
    description="Target speaker extraction via LightTSE-PECA v4.",
    version="4.0.0",
    lifespan=lifespan,
)

# ─── CORS (allow the Vite dev server) ────────────────────────────────────────

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:3000",
        os.getenv("FRONTEND_ORIGIN", ""),
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ─── Serve generated audio files ─────────────────────────────────────────────

app.mount("/outputs", StaticFiles(directory=str(OUTPUT_DIR)), name="outputs")

# ─── Endpoints ───────────────────────────────────────────────────────────────


@app.get("/health")
async def health():
    return {
        "status":       "ok",
        "model_loaded": model is not None,
        "device":       str(DEVICE),
        "checkpoint":   CHECKPOINT_PATH,
    }

@app.post("/extract")
async def extract_audio(
    mixture: UploadFile = File(...),
    reference: UploadFile = File(...)
):
    if model is None:
        raise HTTPException(
            status_code=503,
            detail=(
                "Model not loaded. Place your checkpoint at the path set by "
                "CHECKPOINT_PATH (default: best_model.pt) and restart the server."
            ),
        )

    # ── Read uploads ─────────────────────────────────────────────────────────
    mix_bytes = await mixture.read()
    ref_bytes = await reference.read()

    if not mix_bytes:
        raise HTTPException(status_code=400, detail="'mixture' file is empty.")
    if not ref_bytes:
        raise HTTPException(status_code=400, detail="'reference' file is empty.")

    log.info(
        f"/extract  mix={mixture.filename!r} ({len(mix_bytes)/1024:.1f} KB)  "
        f"ref={reference.filename!r} ({len(ref_bytes)/1024:.1f} KB)"
    )

    # ── Run model ─────────────────────────────────────────────────────────────
    try:
        result = run_extraction(model, mix_bytes, ref_bytes, DEVICE)
    except Exception as exc:
        log.exception("Extraction failed")
        raise HTTPException(status_code=500, detail=f"Extraction error: {exc}")

    # ── Save output WAV ───────────────────────────────────────────────────────
    filename = f"extracted_{uuid.uuid4().hex[:8]}.wav"
    out_path = OUTPUT_DIR / filename
    out_path.write_bytes(result["audio"])

    log.info(f"Done — {result['processing_time']} s  → {filename}")

    return JSONResponse({
        "audio_url":       f"/outputs/{filename}",
        "filename":        filename,
        "processing_time": result["processing_time"],
    })
