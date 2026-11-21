# LightTSE-PECA — FastAPI Backend

Serves the trained **LightTSE-PECA v4** model to the React frontend running at `http://localhost:5173`.

## Quick start

```bash
cd backend
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt

cp .env.example .env
# Edit .env — set CHECKPOINT_PATH to your best_model.pt
```

Download `best_model.pt` from your Google Drive (`librimix_research/checkpoints_v4/best_model.pt`) and place it in the `backend/` folder (or update `CHECKPOINT_PATH`).

```bash
uvicorn main:app --reload --port 8000
```

The API is now live at `http://localhost:8000`.

---

## Endpoints

### `GET /health`
Returns model status and device.

```json
{
  "status": "ok",
  "model_loaded": true,
  "device": "cpu",
  "checkpoint": "best_model.pt"
}
```

### `POST /extract`
**Multipart form fields:**
| Field | Type | Description |
|-------|------|-------------|
| `mixture` | audio file | WAV with two speakers mixed |
| `reference` | audio file | Clean reference utterance of the target speaker |

**Response:**
```json
{
  "audio_url": "/outputs/extracted_a3f2b1c4.wav",
  "filename": "extracted_a3f2b1c4.wav",
  "processing_time": 0.84
}
```

The frontend fetches the WAV from `/outputs/<filename>` and plays it inline.

---

## Model checkpoint

The backend expects the **best_model.pt** saved during training:

```
checkpoints_v4/best_model.pt
```

It must contain either:
- `{"model": <state_dict>, "cfg": {...}}` (from the training loop's best-model save), **or**
- a plain state dict (older format — also supported).

---

## Project structure

```
backend/
├── main.py          # FastAPI app — routes and startup
├── model.py         # LightTSE-PECA v4 architecture (verbatim from notebook)
├── inference.py     # Overlap-add inference and audio I/O
├── requirements.txt
├── .env.example
└── outputs/         # Extracted WAV files served at /outputs/*
```
