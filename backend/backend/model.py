"""LightTSE-PECA v4
================
Changes from v3:
  - ReduceLROnPlateau replaces cosine warm restarts
  - PATIENCE=50 scaled for full-dataset epochs
  - Scheduler patience=15 (scaled from v2's 12)
  - Everything else from v3 kept: full dataset, STFT loss, grad clip warmup
  - Starts from scratch (v3 checkpoint incompatible due to scheduler change)
  - Reuses v2/v3 index cache
"""

import os
import pickle
import random
import shutil
import math

import soundfile as sf
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchaudio
from torch.amp import GradScaler, autocast
from torch.utils.data import DataLoader, Dataset, Subset
from pathlib import Path
from tqdm import tqdm

EPS = 1e-8

# ══════════════════════════════════════════════════════════════
# PATHS
# ══════════════════════════════════════════════════════════════

DRIVE_ROOT  = "/content/drive/MyDrive/librimix_research"
LOCAL_ROOT  = "/content/local_data"
CKPT_DIR    = f"{DRIVE_ROOT}/checkpoints_v4"
AUDIO_DIR   = f"{DRIVE_ROOT}/audio_samples_v4"
CKPT_BEST   = f"{CKPT_DIR}/best_model.pt"
CKPT_LATEST = f"{CKPT_DIR}/latest_checkpoint.pt"

os.makedirs(CKPT_DIR,  exist_ok=True)
os.makedirs(AUDIO_DIR, exist_ok=True)

SR            = 16000
CHUNK_SECS    = 3.0
CHUNK_SAMPLES = int(SR * CHUNK_SECS)

# ══════════════════════════════════════════════════════════════
# MOUNT DRIVE + COPY TO SSD
# ══════════════════════════════════════════════════════════════

def mount_and_copy():
    try:
        from google.colab import drive
        drive.mount('/content/drive', force_remount=False)
        print("Drive mounted.")
    except Exception as e:
        print(f"Drive mount skipped: {e}")

    dataset_src = f"{DRIVE_ROOT}/Libri2Mix"
    dataset_dst = f"{LOCAL_ROOT}/Libri2Mix"

    if os.path.exists(dataset_dst):
        print(f"SSD copy already exists at {dataset_dst} - skipping copy.")
    else:
        print("Copying dataset from Drive to local SSD...")
        tmp_dst = dataset_dst + "_tmp"
        if os.path.exists(tmp_dst):
            shutil.rmtree(tmp_dst)
        shutil.copytree(dataset_src, tmp_dst)
        os.rename(tmp_dst, dataset_dst)
        print("  Copy complete.")

    return LOCAL_ROOT

LIBRIMIX_ROOT = os.getenv("LIBRIMIX_ROOT", "/content/local_data")

# ══════════════════════════════════════════════════════════════
# METRICS
# ══════════════════════════════════════════════════════════════

def si_sdr(est, tgt, eps=EPS):
    est = est - est.mean(dim=-1, keepdim=True)
    tgt = tgt - tgt.mean(dim=-1, keepdim=True)
    proj  = (est * tgt).sum(-1, keepdim=True) / ((tgt**2).sum(-1, keepdim=True) + eps) * tgt
    noise = est - proj
    return 10 * torch.log10((proj**2).sum(-1) / ((noise**2).sum(-1) + eps) + eps)

def si_sdri_batch(est, mix, tgt):
    return (si_sdr(est, tgt) - si_sdr(mix, tgt)).mean().item()

def si_sdri_loss(est, mix, tgt):
    return -(si_sdr(est, tgt) - si_sdr(mix, tgt)).mean()

def gate_entropy_loss(gate, eps=EPS):
    g = gate / (gate.sum(dim=-1, keepdim=True) + eps)
    return -(g * (g + eps).log()).sum(dim=-1).mean()

def multiscale_stft_loss(est, tgt, fft_sizes=(256, 512, 1024)):
    loss = 0.0
    for n in fft_sizes:
        hop = n // 4
        win = torch.hann_window(n, device=est.device)
        E = torch.stft(est.reshape(-1, est.shape[-1]),
                       n, hop, window=win, return_complex=True).abs()
        T = torch.stft(tgt.reshape(-1, tgt.shape[-1]),
                       n, hop, window=win, return_complex=True).abs()
        loss += F.l1_loss((E + EPS).log(), (T + EPS).log())
    return loss / len(fft_sizes)

# ══════════════════════════════════════════════════════════════
# DATASET
# ══════════════════════════════════════════════════════════════

class Libri2MixTSE(Dataset):
    def __init__(self, root, subset="train-100",
                 chunk_samples=CHUNK_SAMPLES, train=True,
                 cache_dir=CKPT_DIR):
        self.root          = Path(root)
        self.chunk_samples = chunk_samples
        self.is_train      = train

        # Try v4 cache, then v3, then v2, then build fresh
        cache_path    = os.path.join(cache_dir, f"index_{subset}.pkl")
        cache_path_v3 = os.path.join(DRIVE_ROOT, "checkpoints_v3", f"index_{subset}.pkl")
        cache_path_v2 = os.path.join(DRIVE_ROOT, "checkpoints_v2", f"index_{subset}.pkl")

        loaded = False
        for cp in [cache_path, cache_path_v3, cache_path_v2]:
            if os.path.exists(cp):
                print(f"  Loading index for {subset} from {Path(cp).parent.name}...",
                      end=" ", flush=True)
                with open(cp, "rb") as f:
                    self.items, self.spk_slot_to_utts = pickle.load(f)
                print("done.")
                loaded = True
                break

        if not loaded:
            print(f"  Building index for {subset} (one-time)...")
            mix_dir_cands = list(self.root.rglob(f"**/{subset}/mix_clean"))
            if not mix_dir_cands:
                raise FileNotFoundError(
                    f"Could not find '{subset}/mix_clean' in {self.root}"
                )
            mix_dir = mix_dir_cands[0]
            s1_dir  = mix_dir.parent / "s1"
            s2_dir  = mix_dir.parent / "s2"

            self.items            = []
            self.spk_slot_to_utts = {}

            for mix_path in tqdm(sorted(mix_dir.glob("*.wav")),
                                 desc=f"  index {subset}"):
                stem  = mix_path.stem
                parts = stem.split("_")
                if len(parts) < 2:
                    continue
                spks   = [p.split("-")[0] for p in parts[:2]]
                src_ps = [str(s1_dir / f"{stem}.wav"),
                          str(s2_dir / f"{stem}.wav")]
                k = len(self.items)
                self.items.append((str(mix_path), src_ps, spks))
                for slot in (0, 1):
                    self.spk_slot_to_utts.setdefault(
                        (spks[slot], slot), []
                    ).append(k)

            os.makedirs(cache_dir, exist_ok=True)
            with open(cache_path, "wb") as f:
                pickle.dump((self.items, self.spk_slot_to_utts), f)
            print(f"  Index saved to {cache_path}")

        # Save to v4 cache if loaded from elsewhere
        if loaded and not os.path.exists(cache_path):
            os.makedirs(cache_dir, exist_ok=True)
            with open(cache_path, "wb") as f:
                pickle.dump((self.items, self.spk_slot_to_utts), f)

        self.valid = [
            k for k, (_, _, spks) in enumerate(self.items)
            if any(
                len(self.spk_slot_to_utts.get((spks[slot], slot), [])) > 1
                for slot in (0, 1)
            )
        ]
        print(f"  {subset}: {len(self.valid)}/{len(self.items)} usable")

    def _abs(self, path):
        p = Path(path)
        return str(p if p.is_absolute() else self.root / p)

    def _read(self, path, start=None, rng=None):
        if rng is None:
            rng = random
        with sf.SoundFile(self._abs(path)) as f:
            n_frames = f.frames
            if start is None:
                start = rng.randint(0, max(0, n_frames - self.chunk_samples))
            f.seek(start)
            x = torch.from_numpy(f.read(self.chunk_samples, dtype="float32"))
        if x.shape[0] < self.chunk_samples:
            x = F.pad(x, (0, self.chunk_samples - x.shape[0]))
        return x, start

    def __len__(self):
        return len(self.valid)

    def __getitem__(self, idx):
        rng = random if self.is_train else random.Random(idx)

        k                    = self.valid[idx]
        mix_p, src_ps, spks = self.items[k]

        valid_slots = [
            s for s in (0, 1)
            if len(self.spk_slot_to_utts.get((spks[s], s), [])) > 1
        ]
        slot = rng.choice(valid_slots)

        mix, start = self._read(mix_p,        start=None,  rng=rng)
        tgt, _     = self._read(src_ps[slot], start=start, rng=rng)

        key   = (spks[slot], slot)
        cands = [c for c in self.spk_slot_to_utts[key] if c != k]
        ref_k = rng.choice(cands)
        ref_p = self.items[ref_k][1][slot]
        ref, _ = self._read(ref_p, rng=rng)

        m_scale = mix.abs().max() + EPS
        return mix / m_scale, tgt / m_scale, ref / (ref.abs().max() + EPS)

# ══════════════════════════════════════════════════════════════
# ARCHITECTURE  (unchanged)
# ══════════════════════════════════════════════════════════════

class DepthwiseSeparableBlock(nn.Module):
    def __init__(self, channels, hidden, kernel_size=3, dilation=1):
        super().__init__()
        pad = (kernel_size - 1) * dilation // 2
        self.net = nn.Sequential(
            nn.Conv1d(channels, hidden, 1),
            nn.PReLU(), nn.GroupNorm(1, hidden, eps=EPS),
            nn.Conv1d(hidden, hidden, kernel_size,
                      dilation=dilation, padding=pad, groups=hidden),
            nn.PReLU(), nn.GroupNorm(1, hidden, eps=EPS),
            nn.Conv1d(hidden, channels, 1),
        )
    def forward(self, x): return x + self.net(x)


class SpeakerEncoder(nn.Module):
    def __init__(self, N):
        super().__init__()
        self.process = DepthwiseSeparableBlock(N, N * 2, kernel_size=3, dilation=1)
        self.attn = nn.Sequential(
            nn.Conv1d(N, N // 2, 1), nn.Tanh(),
            nn.Conv1d(N // 2, N, 1), nn.Softmax(dim=-1),
        )
    def forward(self, ref):
        f = self.process(ref)
        return (f * self.attn(f)).sum(dim=-1, keepdim=True)


class PECAv5b_Lite(nn.Module):
    def __init__(self, N):
        super().__init__()
        self.align = nn.Conv1d(N, N, 1, bias=False)
        self.mix   = nn.Parameter(torch.tensor(2.0))

    def forward(self, x, spk_emb):
        N     = x.shape[1]
        q     = self.align(spk_emb)
        gate  = torch.sigmoid((q * x) / (N ** 0.5))
        alpha = torch.sigmoid(self.mix)
        return alpha * (gate * x) + (1 - alpha) * x, gate


class FiLM(nn.Module):
    def __init__(self, N):
        super().__init__()
        self.gamma = nn.Conv1d(N, N, 1)
        self.beta  = nn.Conv1d(N, N, 1)
    def forward(self, x, spk_emb):
        return self.gamma(spk_emb) * x + self.beta(spk_emb)


class LightTSE_PECA(nn.Module):
    def __init__(self, N=64, L=32, num_stacks=2, blocks_per_stack=7):
        super().__init__()
        self.N          = N
        self.L          = L
        self.num_stacks = num_stacks
        self.bps        = blocks_per_stack
        self.encoder    = nn.Conv1d(1, N, L, stride=L // 2, bias=False)
        self.decoder    = nn.ConvTranspose1d(N, 1, L, stride=L // 2, bias=False)
        self.input_norm = nn.GroupNorm(1, N, eps=EPS)
        self.spk_encoder = SpeakerEncoder(N)
        self.peca        = PECAv5b_Lite(N)
        self.separator   = nn.Sequential(*[
            DepthwiseSeparableBlock(N, N * 2, kernel_size=3, dilation=2 ** i)
            for _ in range(num_stacks) for i in range(blocks_per_stack)
        ])
        self.film      = FiLM(N)
        self.mask_conv = nn.Sequential(nn.Conv1d(N, N, 1), nn.Sigmoid())

    def cfg(self):
        return dict(N=self.N, L=self.L,
                    num_stacks=self.num_stacks, blocks_per_stack=self.bps)

    def forward(self, mixture, ref):
        if mixture.dim() == 2: mixture = mixture.unsqueeze(1)
        if ref.dim() == 2:     ref     = ref.unsqueeze(1)
        T       = mixture.shape[-1]
        enc     = self.encoder(mixture)
        ref_enc = self.encoder(ref)
        feats   = F.relu(self.input_norm(enc))
        ref_f   = F.relu(self.input_norm(ref_enc))
        spk     = self.spk_encoder(ref_f)
        fused, gate = self.peca(feats, spk)
        sep     = self.separator(fused)
        out     = self.film(sep, spk)
        mask    = self.mask_conv(out)
        est     = self.decoder(enc * mask).squeeze(1)
        if   est.shape[-1] > T: est = est[..., :T]
        elif est.shape[-1] < T: est = F.pad(est, (0, T - est.shape[-1]))
        return est, gate

    def freeze_separator(self):
        for p in self.separator.parameters(): p.requires_grad = False

    def unfreeze_separator(self):
        for p in self.separator.parameters(): p.requires_grad = True

    def param_count(self):
        return sum(p.numel() for p in self.parameters())

# ══════════════════════════════════════════════════════════════
# OPTIMIZER
# ══════════════════════════════════════════════════════════════

def build_optimizer(model, base_lr=1e-3):
    return torch.optim.Adam([
        {'params': [p for n, p in model.named_parameters()
                    if 'peca.mix' not in n and 'peca.align' not in n],
         'lr': base_lr},
        {'params': list(model.peca.align.parameters()), 'lr': base_lr * 3},
        {'params': [model.peca.mix],                    'lr': base_lr * 10},
    ])

# ══════════════════════════════════════════════════════════════
# EPOCH
# ══════════════════════════════════════════════════════════════

def run_epoch(model, loader, optimizer, device, scaler,
              train=True, gate_reg=0.1, stft_weight=0.5, clip_norm=5.0):
    model.train() if train else model.eval()
    total, n = 0.0, 0
    if train:
        optimizer.zero_grad()

    ctx  = torch.enable_grad() if train else torch.no_grad()
    pbar = tqdm(loader, leave=False, desc="train" if train else "val  ")

    with ctx:
        for mix, tgt, ref in pbar:
            mix = mix.to(device)
            tgt = tgt.to(device)
            ref = ref.to(device)

            with autocast("cuda", enabled=(device.type == "cuda")):
                est, gate = model(mix, ref)

            est_f = est.float()
            mix_f = mix.float()
            tgt_f = tgt.float()

            loss = (si_sdri_loss(est_f, mix_f, tgt_f)
                    + gate_reg    * gate_entropy_loss(gate.float())
                    + stft_weight * multiscale_stft_loss(est_f, tgt_f))

            if train:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), clip_norm)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad()

            total += si_sdri_batch(est_f.detach(), mix_f, tgt_f)
            n     += 1
            pbar.set_postfix(sdri=f"{total/n:.2f}")

    return total / n

# ══════════════════════════════════════════════════════════════
# TEST EVALUATION
# ══════════════════════════════════════════════════════════════

def evaluate_test(model, test_loader, device):
    model.eval()
    all_sdri = []
    with torch.no_grad():
        for mix, tgt, ref in tqdm(test_loader, desc="test"):
            mix, tgt, ref = mix.to(device), tgt.to(device), ref.to(device)
            with autocast("cuda", enabled=(device.type == "cuda")):
                est, _ = model(mix, ref)
            est_f, mix_f, tgt_f = est.float(), mix.float(), tgt.float()
            all_sdri.extend(
                (si_sdr(est_f, tgt_f) - si_sdr(mix_f, tgt_f)).tolist()
            )
    mean = sum(all_sdri) / len(all_sdri)
    std  = torch.tensor(all_sdri).std().item()
    print(f"\n{'═'*52}")
    print(f"  TEST SET RESULTS")
    print(f"{'═'*52}")
    print(f"  SI-SDRi : {mean:.2f} ± {std:.2f} dB")
    print(f"  n       : {len(all_sdri)} utterances")
    print(f"  Params  : {model.param_count():,}")
    print(f"{'═'*52}")
    return mean

# ══════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════
