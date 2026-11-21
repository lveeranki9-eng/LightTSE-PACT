# LightTSE-PECA Research Dashboard

A responsive React + Vite + Tailwind CSS frontend for the LightTSE-PECA v4 target speaker extraction project.

## Run locally

```bash
npm install
cp .env.example .env
npm run dev
```

Open the local Vite URL printed in the terminal.

## Backend connection

Set `VITE_API_BASE_URL` in `.env`, for example:

```env
VITE_API_BASE_URL=http://localhost:8000
```

The extraction page currently expects this API contract:

- `GET /health` → any successful 2xx response indicates the API is reachable.
- `POST /extract` → `multipart/form-data` with fields `mixture` and `reference`.

The extraction endpoint may return either:

1. A WAV/audio response body (the frontend treats it as the extracted audio), or
2. JSON such as:

```json
{
  "audio_url": "/results/extracted_target.wav",
  "filename": "extracted_target.wav",
  "processing_time": 0.52
}
```

If your FastAPI route uses different field names or response structure, update the `FormData` field names and response handling in `src/App.jsx`.

