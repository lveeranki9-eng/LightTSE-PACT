"""
Inference helpers for LightTSE-PECA v4.

Overlap-add (OLA) strategy:
  - 3-second chunks at 16 kHz
  - 50 % overlap
  - Hann window applied before accumulating
"""

import io
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F
import torchaudio
import torchaudio.transforms as T

from model import LightTSE_PECA

SR           = 16_000
CHUNK_SECS   = 3.0
CHUNK_SAMPLES = int(SR * CHUNK_SECS)
OVERLAP      = 0.5                        # 50 % overlap
HOP_SAMPLES  = int(CHUNK_SAMPLES * (1 - OVERLAP))

EPS = 1e-8


# ─── Load checkpoint ────────────────────────────────────────────────────────

def load_model(checkpoint_path: str | Path,
               device: torch.device | None = None) -> LightTSE_PECA:
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=True)

    # Support both "best" checkpoint (only model weights) and "latest"
    # checkpoint (full training state).
    cfg = ckpt.get("cfg", dict(N=64, L=32, num_stacks=2, blocks_per_stack=7))
    model = LightTSE_PECA(**cfg).to(device)
    state = ckpt.get("model", ckpt)          # fall back to raw state dict
    model.load_state_dict(state)
    model.eval()
    return model


# ─── Audio I/O helpers ───────────────────────────────────────────────────────

def load_audio(data: bytes, target_sr: int = SR) -> torch.Tensor:
    """Load audio bytes → mono float32 tensor [1, T] at target_sr."""
    buf = io.BytesIO(data)
    wav, sr = sf.read(buf, dtype="float32", always_2d=False)
    wav = np.asarray(wav, dtype=np.float32)

    if wav.ndim == 1:
        wav = wav[np.newaxis, :]
    else:
        wav = wav.T
        if wav.shape[0] > 1:
            wav = wav.mean(axis=0, keepdims=True)

    wav = torch.from_numpy(wav).float()
    if sr != target_sr:
        wav = T.Resample(sr, target_sr)(wav)
    return wav                                         # [1, T]


def audio_to_bytes(wav: torch.Tensor, sr: int = SR) -> bytes:
    """Float32 tensor [1, T] → WAV bytes."""
    arr = wav.detach().cpu().numpy().astype(np.float32)
    if arr.ndim == 2 and arr.shape[0] == 1:
        arr = arr[0]
    elif arr.ndim == 2:
        arr = arr.mean(axis=0)

    buf = io.BytesIO()
    sf.write(buf, arr, sr, format="WAV")
    buf.seek(0)
    return buf.read()


# ─── Overlap-add inference ───────────────────────────────────────────────────

def _hann_window(length: int) -> torch.Tensor:
    return torch.hann_window(length)


def ola_extract(model: LightTSE_PECA,
                mixture: torch.Tensor,
                reference: torch.Tensor,
                device: torch.device) -> torch.Tensor:
    """
    Full-utterance target-speaker extraction via overlap-add.

    Args:
        model     : loaded LightTSE_PECA model
        mixture   : [1, T_mix]  — may be any length
        reference : [1, T_ref]  — reference utterance
        device    : torch device

    Returns:
        estimated : [1, T_mix]  — extracted waveform, same length as input
    """
    mixture   = mixture.to(device)
    reference = reference.to(device)

    T = mixture.shape[-1]

    # --- encode reference once (pad/trim to one chunk) ----------------------
    ref_chunk = mixture.new_zeros(1, CHUNK_SAMPLES)
    ref_len   = min(reference.shape[-1], CHUNK_SAMPLES)
    ref_chunk[0, :ref_len] = reference[0, :ref_len]

    # --- pad mixture so it covers an integer number of hops -----------------
    n_chunks = max(1, int(np.ceil((T - CHUNK_SAMPLES) / HOP_SAMPLES)) + 1)
    total_padded = HOP_SAMPLES * (n_chunks - 1) + CHUNK_SAMPLES
    mix_padded   = F.pad(mixture, (0, total_padded - T))   # [1, total_padded]

    # --- OLA accumulators ---------------------------------------------------
    out_acc = torch.zeros(1, total_padded, device=device)
    win_acc = torch.zeros(total_padded, device=device)
    win     = _hann_window(CHUNK_SAMPLES).to(device)

    with torch.no_grad():
        for i in range(n_chunks):
            start = i * HOP_SAMPLES
            end   = start + CHUNK_SAMPLES
            chunk = mix_padded[:, start:end]             # [1, CHUNK_SAMPLES]
            # normalise per chunk to match training distribution
            scale = chunk.abs().max() + EPS
            est, _ = model(chunk / scale, ref_chunk / (ref_chunk.abs().max() + EPS))
            est = est * scale                             # de-normalise
            out_acc[:, start:end] += est * win
            win_acc[start:end]    += win

    # avoid division by zero at edges
    win_acc = win_acc.clamp(min=EPS)
    result  = out_acc / win_acc
    return result[:, :T]                                  # trim to original length


# ─── High-level entry point ──────────────────────────────────────────────────

def run_extraction(model: LightTSE_PECA,
                   mixture_bytes: bytes,
                   reference_bytes: bytes,
                   device: torch.device) -> dict:
    """
    Full pipeline:
    Audio bytes in -> extracted audio out.
    """
    t0 = time.perf_counter()

    mixture   = load_audio(mixture_bytes)
    reference = load_audio(reference_bytes)

    estimated = ola_extract(model, mixture, reference, device)

    wav_bytes = audio_to_bytes(estimated)

    return {
        "audio":           wav_bytes,
        "processing_time": round(time.perf_counter() - t0, 3),
    }
