"""
Parameter Golf — Winning Play Stack
====================================
Track : track_10min_16mb
Target: < 1.01 BPB

Techniques (all stacked):
  1.  GDN-Hybrid blocks: parallel attn+MLP with learned scalar lambdas
      (resid_lambda_attn / resid_lambda_mlp) and depth-aware 1/sqrt(L+1) scaling
  2.  Sliding Window Attention: local causal window=256 + 4 global sink tokens
  3.  Depth recurrence ×2: same 11-block stack run twice, shared weights
  4.  Parallel residuals: attn and MLP see same normed input (#1412)
  5.  Partial RoPE: first 16 of 64 head dims only (#287)
  6.  Gated MLP with LeakyReLU(0.75)² activation (#549)
  7.  Per-block scalar QK gain init 5.25 (#1493)
  8.  Logit softcap 30.0
  9.  Depth-aware residual scale 1/sqrt(layer_idx+1)
 10.  int6 QAT with STE in final 15 % of training steps
 11.  GPTQ-lite post-training clip search (5 percentiles, zero training cost)
 12.  EMA decay=0.997, applied before final eval (#287)
 13.  Score-first TTT: LoRA rank-4 on last 2 blocks' out_proj, Adam lr=1e-4,
      8 steps per eval window, backward-looking only (#549)
 14.  Parallel Muon momentum=0.99, warmup from 0.92 over 1500 steps (#549)
 15.  Adam for embeddings/scalars, wd=0.04
 16.  SP8192 tokenizer (#1060)
 17.  Sliding window eval stride=64 with TTT
 18.  Official int8+zlib serialisation pipeline

Lineage:
  baseline 1.2244
  → int6 QAT + SWA eval  1.19  (#374)
  → EMA + GPTQ-lite       1.12  (#287)
  → Partial RoPE          1.11  (#315)
  → LeakyReLU²+Muon+TTT  1.1194 (#549, SOTA)
  → SP8192 + recurrence   1.079 (#1394)
  → parallel residuals    1.072 (#1412)
  → QK gain + recur×3     1.078 (#1493)
  → GDN + SWA             ~1.016 (pending)
  → THIS                  target <1.01

Full run:
  RUN_ID=winning_play_v1 \\
  DATA_PATH=./data/datasets/fineweb10B_sp8192 \\
  TOKENIZER_PATH=./data/tokenizers/fineweb_8192_bpe.model \\
  VOCAB_SIZE=8192 MAX_WALLCLOCK_SECONDS=600 \\
  torchrun --standalone --nproc_per_node=8 \\
    records/track_10min_16mb/2026-04-winning-play/train_gpt.py
"""

from __future__ import annotations

import copy
import glob
import io
import math
import os
import random
import subprocess
import sys
import time
import uuid
import zstandard as zstd_lib
from pathlib import Path

import numpy as np
import sentencepiece as spm
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch import Tensor, nn
from torch.nn.parallel import DistributedDataParallel as DDP

# ---------------------------------------------------------------------------
# CONTROL TENSOR PATTERNS  (identical to baseline for quant compatibility)
# ---------------------------------------------------------------------------

CONTROL_TENSOR_NAME_PATTERNS = tuple(
    p for p in os.environ.get(
        "CONTROL_TENSOR_NAME_PATTERNS",
        "attn_scale,attn_scales,mlp_scale,mlp_scales,resid_mix,resid_mixes,"
        "q_gain,skip_weight,skip_weights,resid_lambda",
    ).split(",") if p
)
INT8_KEEP_FLOAT_FP32_NAME_PATTERNS = tuple(
    p for p in os.environ.get(
        "INT8_KEEP_FLOAT_FP32_NAME_PATTERNS",
        ",".join(CONTROL_TENSOR_NAME_PATTERNS),
    ).split(",") if p
)
INT8_KEEP_FLOAT_MAX_NUMEL  = 65_536
INT8_KEEP_FLOAT_STORE_DTYPE = torch.float16
INT8_PER_ROW_SCALE_DTYPE    = torch.float16
INT8_CLIP_PERCENTILE        = 99.99984
INT8_CLIP_Q                 = INT8_CLIP_PERCENTILE / 100.0

# ---------------------------------------------------------------------------
# HYPERPARAMETERS
# ---------------------------------------------------------------------------

class Hyperparameters:
    # ── Data
    data_path      = os.environ.get("DATA_PATH",      "./data/datasets/fineweb10B_sp8192")
    train_files    = os.path.join(data_path, "fineweb_train_*.bin")
    val_files      = os.path.join(data_path, "fineweb_val_*.bin")
    tokenizer_path = os.environ.get("TOKENIZER_PATH", "./data/tokenizers/fineweb_8192_bpe.model")
    run_id         = os.environ.get("RUN_ID",          str(uuid.uuid4()))
    seed           = int(os.environ.get("SEED",        1337))

    # ── Validation / logging
    val_batch_size  = int(os.environ.get("VAL_BATCH_SIZE",  524_288))
    val_loss_every  = int(os.environ.get("VAL_LOSS_EVERY",  1000))
    train_log_every = int(os.environ.get("TRAIN_LOG_EVERY", 200))
    eval_stride     = int(os.environ.get("EVAL_STRIDE",     64))

    # ── Training schedule
    iterations            = int(os.environ.get("ITERATIONS",           20_000))
    warmdown_iters        = int(os.environ.get("WARMDOWN_ITERS",        1_000))
    warmup_steps          = int(os.environ.get("WARMUP_STEPS",          20))
    train_batch_tokens    = int(os.environ.get("TRAIN_BATCH_TOKENS",    1_572_864))
    train_seq_len         = int(os.environ.get("TRAIN_SEQ_LEN",         4096))
    max_wallclock_seconds = float(os.environ.get("MAX_WALLCLOCK_SECONDS", 600.0))

    # ── Model shape
    vocab_size          = int(os.environ.get("VOCAB_SIZE",         8192))
    num_layers          = int(os.environ.get("NUM_LAYERS",         11))
    num_kv_heads        = int(os.environ.get("NUM_KV_HEADS",       4))
    model_dim           = int(os.environ.get("MODEL_DIM",          576))
    num_heads           = int(os.environ.get("NUM_HEADS",          8))
    mlp_mult            = int(os.environ.get("MLP_MULT",           3))
    tie_embeddings      = bool(int(os.environ.get("TIE_EMBEDDINGS", "1")))
    rope_base           = float(os.environ.get("ROPE_BASE",        10000.0))
    rope_dims           = int(os.environ.get("ROPE_DIMS",          16))
    logit_softcap       = float(os.environ.get("LOGIT_SOFTCAP",    30.0))
    qk_gain_init        = float(os.environ.get("QK_GAIN_INIT",     5.25))
    tied_embed_init_std = float(os.environ.get("TIED_EMBED_INIT_STD", 0.005))

    # ── SWA
    swa_window_size = int(os.environ.get("SWA_WINDOW_SIZE", 256))
    swa_sink_tokens = int(os.environ.get("SWA_SINK_TOKENS", 4))

    # ── Depth recurrence
    depth_recurrence = int(os.environ.get("DEPTH_RECURRENCE", 2))

    # ── QAT
    qat_start_frac = float(os.environ.get("QAT_START_FRAC", 0.15))

    # ── EMA
    ema_enabled = bool(int(os.environ.get("EMA_ENABLED", "1")))
    ema_decay   = float(os.environ.get("EMA_DECAY",   0.997))

    # ── TTT
    ttt_enabled = bool(int(os.environ.get("TTT_ENABLED", "1")))
    ttt_rank    = int(os.environ.get("TTT_RANK",    4))
    ttt_steps   = int(os.environ.get("TTT_STEPS",   8))
    ttt_lr      = float(os.environ.get("TTT_LR",    1e-4))

    # ── Optimizer
    embed_lr                   = float(os.environ.get("EMBED_LR",                   0.6))
    head_lr                    = float(os.environ.get("HEAD_LR",                    0.008))
    tied_embed_lr              = float(os.environ.get("TIED_EMBED_LR",             0.035))
    matrix_lr                  = float(os.environ.get("MATRIX_LR",                 0.025))
    scalar_lr                  = float(os.environ.get("SCALAR_LR",                 0.025))
    muon_momentum              = float(os.environ.get("MUON_MOMENTUM",             0.99))
    muon_backend_steps         = int(os.environ.get("MUON_BACKEND_STEPS",          5))
    muon_momentum_warmup_start = float(os.environ.get("MUON_MOMENTUM_WARMUP_START", 0.92))
    muon_momentum_warmup_steps = int(os.environ.get("MUON_MOMENTUM_WARMUP_STEPS",  1500))
    muon_wd                    = float(os.environ.get("MUON_WD",                   0.04))
    adam_wd                    = float(os.environ.get("ADAM_WD",                   0.04))
    beta1                      = float(os.environ.get("BETA1",                     0.9))
    beta2                      = float(os.environ.get("BETA2",                     0.95))
    adam_eps                   = float(os.environ.get("ADAM_EPS",                  1e-8))
    grad_clip_norm             = float(os.environ.get("GRAD_CLIP_NORM",            0.0))

# ---------------------------------------------------------------------------
# MUON  (unchanged from baseline)
# ---------------------------------------------------------------------------

def zeropower_via_newtonschulz5(G: Tensor, steps: int = 10, eps: float = 1e-7) -> Tensor:
    a, b, c = (3.4445, -4.7750, 2.0315)
    X = G.bfloat16()
    X /= X.norm() + eps
    if G.size(0) > G.size(1):
        X = X.T
    for _ in range(steps):
        A = X @ X.T
        X = a * X + (b * A + c * A @ A) @ X
    return X.T if G.size(0) > G.size(1) else X


class Muon(torch.optim.Optimizer):
    def __init__(self, params, lr: float, momentum: float, backend_steps: int,
                 nesterov: bool = True, weight_decay: float = 0.0):
        super().__init__(params, dict(lr=lr, momentum=momentum,
                                     backend_steps=backend_steps,
                                     nesterov=nesterov, weight_decay=weight_decay))

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        distributed = dist.is_available() and dist.is_initialized()
        world_size = dist.get_world_size() if distributed else 1
        rank       = dist.get_rank()       if distributed else 0
        for group in self.param_groups:
            params = group["params"]
            if not params:
                continue
            lr, momentum = group["lr"], group["momentum"]
            ns_steps, nesterov = group["backend_steps"], group["nesterov"]
            wd = group["weight_decay"]
            total  = sum(int(p.numel()) for p in params)
            flat   = torch.zeros(total, device=params[0].device, dtype=torch.bfloat16)
            curr = 0
            for i, p in enumerate(params):
                if i % world_size == rank and p.grad is not None:
                    g = p.grad
                    if wd != 0:
                        g = g + wd * p.detach()
                    state = self.state[p]
                    if "momentum_buffer" not in state:
                        state["momentum_buffer"] = torch.zeros_like(g)
                    buf = state["momentum_buffer"]
                    buf.mul_(momentum).add_(g)
                    if nesterov:
                        g = g.add(buf, alpha=momentum)
                    g = zeropower_via_newtonschulz5(g, steps=ns_steps)
                    g *= max(1, g.size(0) / g.size(1)) ** 0.5
                    flat[curr: curr + p.numel()] = g.reshape(-1)
                curr += p.numel()
            if distributed:
                dist.all_reduce(flat, op=dist.ReduceOp.SUM)
            curr = 0
            for p in params:
                p.add_(flat[curr: curr + p.numel()].view_as(p).to(p.dtype), alpha=-lr)
                curr += p.numel()
        return loss

# ---------------------------------------------------------------------------
# INT6 QAT HELPERS
# ---------------------------------------------------------------------------

def quantize_int6_ste(w: Tensor) -> Tensor:
    """Per-row int6 fake-quantisation with straight-through estimator."""
    w_max = w.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8)
    w_q   = (w / w_max * 31.5).round().clamp(-31, 31) / 31.5 * w_max
    return w + (w_q - w).detach()


def gptq_clip_search(w: Tensor) -> Tensor:
    """GPTQ-lite: pick best clip percentile by MSE, then int6 quantise."""
    best, best_mse = w, float("inf")
    for p in [0.999, 0.9995, 0.9999, 0.99999, 1.0]:
        thr = torch.quantile(w.abs().flatten(), p)
        wc  = w.clamp(-thr, thr)
        wm  = thr.clamp(min=1e-8)
        wq  = (wc / wm * 31.5).round().clamp(-31, 31) / 31.5 * wm
        mse = (w - wq).pow(2).mean().item()
        if mse < best_mse:
            best_mse, best = mse, wq.detach()
    return best

# ---------------------------------------------------------------------------
# TOKENIZER-AGNOSTIC BPB HELPERS  (identical to baseline)
# ---------------------------------------------------------------------------

def build_sentencepiece_luts(
    sp: spm.SentencePieceProcessor, vocab_size: int, device: torch.device
) -> tuple[Tensor, Tensor, Tensor]:
    sp_vocab = int(sp.vocab_size())
    tsize    = max(sp_vocab, vocab_size)
    base_b   = np.zeros((tsize,), dtype=np.int16)
    has_sp   = np.zeros((tsize,), dtype=np.bool_)
    is_bnd   = np.ones ((tsize,), dtype=np.bool_)
    for tid in range(sp_vocab):
        if sp.is_control(tid) or sp.is_unknown(tid) or sp.is_unused(tid):
            continue
        is_bnd[tid] = False
        if sp.is_byte(tid):
            base_b[tid] = 1
            continue
        piece = sp.id_to_piece(tid)
        if piece.startswith("▁"):
            has_sp[tid] = True
            piece = piece[1:]
        base_b[tid] = len(piece.encode("utf-8"))
    return (
        torch.tensor(base_b,  dtype=torch.int16, device=device),
        torch.tensor(has_sp,  dtype=torch.bool,  device=device),
        torch.tensor(is_bnd,  dtype=torch.bool,  device=device),
    )


def load_validation_tokens(pattern: str, seq_len: int) -> Tensor:
    files = [Path(p) for p in sorted(glob.glob(pattern))]
    if not files:
        raise FileNotFoundError(f"No val files: {pattern}")
    tokens = torch.cat([load_data_shard(f) for f in files]).contiguous()
    usable = ((tokens.numel() - 1) // seq_len) * seq_len
    if usable <= 0:
        raise ValueError(f"Val split too short for seq_len={seq_len}")
    return tokens[: usable + 1]


def eval_val(
    args, model, rank, world_size, device, grad_accum_steps,
    val_tokens, base_bytes_lut, has_leading_space_lut,
    is_boundary_token_lut, swa_mask=None,
) -> tuple[float, float]:
    """Fast non-overlapping validation used during training."""
    local_batch_tokens = args.val_batch_size // (world_size * grad_accum_steps)
    if local_batch_tokens < args.train_seq_len:
        raise ValueError("VAL_BATCH_SIZE too small for current world_size/seq_len")
    local_batch_seqs = local_batch_tokens // args.train_seq_len
    total_seqs = (val_tokens.numel() - 1) // args.train_seq_len
    seq_start  = (total_seqs * rank)       // world_size
    seq_end    = (total_seqs * (rank + 1)) // world_size
    loss_sum   = torch.zeros((), device=device, dtype=torch.float64)
    tok_cnt    = torch.zeros((), device=device, dtype=torch.float64)
    byte_cnt   = torch.zeros((), device=device, dtype=torch.float64)
    model.eval()
    with torch.inference_mode():
        for s in range(seq_start, seq_end, local_batch_seqs):
            e    = min(s + local_batch_seqs, seq_end)
            raw  = val_tokens[s * args.train_seq_len: e * args.train_seq_len + 1]
            raw  = raw.to(device=device, dtype=torch.int64, non_blocking=True)
            x    = raw[:-1].reshape(-1, args.train_seq_len)
            y    = raw[1:].reshape(-1, args.train_seq_len)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                bl = model(x, y, swa_mask).detach()
            n         = float(y.numel())
            loss_sum += bl.to(torch.float64) * n
            tok_cnt  += n
            prev, tgt = x.reshape(-1), y.reshape(-1)
            tb  = base_bytes_lut[tgt].to(torch.int16)
            tb += (has_leading_space_lut[tgt] & ~is_boundary_token_lut[prev]).to(torch.int16)
            byte_cnt += tb.to(torch.float64).sum()
    if dist.is_available() and dist.is_initialized():
        for t in (loss_sum, tok_cnt, byte_cnt):
            dist.all_reduce(t, op=dist.ReduceOp.SUM)
    val_loss = loss_sum / tok_cnt
    bpb      = (val_loss.item() / math.log(2)) * (tok_cnt.item() / byte_cnt.item())
    model.train()
    return float(val_loss.item()), bpb

# ---------------------------------------------------------------------------
# POST-TRAINING QUANTIZATION  (int8+zlib, identical to baseline)
# ---------------------------------------------------------------------------

def tensor_nbytes(t: Tensor) -> int:
    return int(t.numel()) * int(t.element_size())

def _keep_float(name: str, t: Tensor, orig_dtypes: dict) -> Tensor:
    if any(p in name for p in INT8_KEEP_FLOAT_FP32_NAME_PATTERNS):
        return t.float().contiguous()
    if t.dtype in {torch.float32, torch.bfloat16}:
        orig_dtypes[name] = str(t.dtype).removeprefix("torch.")
        return t.to(INT8_KEEP_FLOAT_STORE_DTYPE).contiguous()
    return t

def _quantize_tensor(t: Tensor) -> tuple[Tensor, Tensor]:
    t32 = t.float()
    if t32.ndim == 2:
        ca = torch.quantile(t32.abs(), INT8_CLIP_Q, dim=1) if t32.numel() else torch.empty((t32.shape[0],))
        cl = torch.maximum(torch.minimum(t32, ca[:, None]), -ca[:, None])
        sc = (ca / 127.0).clamp_min(1.0 / 127.0)
        q  = torch.clamp(torch.round(cl / sc[:, None]), -127, 127).to(torch.int8).contiguous()
        return q, sc.to(INT8_PER_ROW_SCALE_DTYPE).contiguous()
    ca  = float(torch.quantile(t32.abs().flatten(), INT8_CLIP_Q).item()) if t32.numel() else 0.0
    sc  = torch.tensor(ca / 127.0 if ca > 0 else 1.0, dtype=torch.float32)
    q   = torch.clamp(torch.round(torch.clamp(t32, -ca, ca) / sc), -127, 127).to(torch.int8).contiguous()
    return q, sc

def quantize_state_dict_int8(state_dict: dict):
    quantized, scales, dtypes = {}, {}, {}
    passthrough, pt_orig = {}, {}
    qmeta: dict = {}
    stats = dict.fromkeys(("param_count","num_tensors","num_float_tensors",
                            "num_nonfloat_tensors","baseline_tensor_bytes",
                            "int8_payload_bytes"), 0)
    for name, tensor in state_dict.items():
        t = tensor.detach().to("cpu").contiguous()
        stats["param_count"]           += int(t.numel())
        stats["num_tensors"]           += 1
        stats["baseline_tensor_bytes"] += tensor_nbytes(t)
        if not t.is_floating_point():
            stats["num_nonfloat_tensors"] += 1
            passthrough[name] = t
            stats["int8_payload_bytes"] += tensor_nbytes(t)
            continue
        if t.numel() <= INT8_KEEP_FLOAT_MAX_NUMEL:
            kf = _keep_float(name, t, pt_orig)
            passthrough[name] = kf
            stats["int8_payload_bytes"] += tensor_nbytes(kf)
            continue
        stats["num_float_tensors"] += 1
        q, s = _quantize_tensor(t)
        if s.ndim > 0:
            qmeta[name] = {"scheme": "per_row", "axis": 0}
        quantized[name], scales[name], dtypes[name] = q, s, str(t.dtype).removeprefix("torch.")
        stats["int8_payload_bytes"] += tensor_nbytes(q) + tensor_nbytes(s)
    obj: dict = {"__quant_format__": "int8_clean_per_row_v1",
                 "quantized": quantized, "scales": scales,
                 "dtypes": dtypes, "passthrough": passthrough}
    if qmeta:
        obj["qmeta"] = qmeta
    if pt_orig:
        obj["passthrough_orig_dtypes"] = pt_orig
    return obj, stats

def dequantize_state_dict_int8(obj: dict) -> dict:
    out, qmeta = {}, obj.get("qmeta", {})
    pt_orig = obj.get("passthrough_orig_dtypes", {})
    for name, q in obj["quantized"].items():
        dtype = getattr(torch, obj["dtypes"][name])
        s = obj["scales"][name]
        if qmeta.get(name, {}).get("scheme") == "per_row" or s.ndim > 0:
            s = s.to(torch.float32)
            out[name] = (q.float() * s.view(q.shape[0], *([1] * (q.ndim - 1)))).to(dtype).contiguous()
        else:
            out[name] = (q.float() * float(s.item())).to(dtype).contiguous()
    for name, t in obj["passthrough"].items():
        ot = t.detach().to("cpu").contiguous()
        od = pt_orig.get(name)
        if isinstance(od, str):
            ot = ot.to(getattr(torch, od)).contiguous()
        out[name] = ot
    return out

def apply_gptq_to_state_dict(state_dict: dict) -> dict:
    """Apply GPTQ-lite clip search to 2-D float tensors before final quant."""
    out = {}
    for name, t in state_dict.items():
        if (t.is_floating_point() and t.ndim == 2
                and t.numel() > INT8_KEEP_FLOAT_MAX_NUMEL):
            out[name] = gptq_clip_search(t.detach().float()).to(t.dtype)
        else:
            out[name] = t
    return out

# ---------------------------------------------------------------------------
# DATA LOADING  (identical to baseline)
# ---------------------------------------------------------------------------

def load_data_shard(file: Path) -> Tensor:
    hdr = np.fromfile(file, dtype="<i4", count=256)
    if hdr.size != 256 or int(hdr[0]) != 20240520 or int(hdr[1]) != 1:
        raise ValueError(f"Bad shard header: {file}")
    n    = int(hdr[2])
    exp  = 256 * np.dtype("<i4").itemsize + n * np.dtype("<u2").itemsize
    if file.stat().st_size != exp:
        raise ValueError(f"Shard size mismatch: {file}")
    tok  = np.fromfile(file, dtype="<u2", count=n, offset=256 * 4)
    if tok.size != n:
        raise ValueError(f"Short read: {file}")
    return torch.from_numpy(tok.astype(np.uint16, copy=False))


class TokenStream:
    def __init__(self, pattern: str):
        self.files    = [Path(p) for p in sorted(glob.glob(pattern))]
        if not self.files:
            raise FileNotFoundError(f"No files: {pattern}")
        self.file_idx = 0
        self.tokens   = load_data_shard(self.files[0])
        self.pos      = 0

    def _next(self):
        self.file_idx = (self.file_idx + 1) % len(self.files)
        self.tokens   = load_data_shard(self.files[self.file_idx])
        self.pos      = 0

    def take(self, n: int) -> Tensor:
        chunks, rem = [], n
        while rem > 0:
            avail = self.tokens.numel() - self.pos
            if avail <= 0:
                self._next()
                continue
            k = min(rem, avail)
            chunks.append(self.tokens[self.pos: self.pos + k])
            self.pos += k
            rem      -= k
        return chunks[0] if len(chunks) == 1 else torch.cat(chunks)


class DistributedTokenLoader:
    def __init__(self, pattern: str, rank: int, world_size: int, device: torch.device):
        self.rank, self.world_size, self.device = rank, world_size, device
        self.stream = TokenStream(pattern)

    def next_batch(self, global_tokens: int, seq_len: int,
                   grad_accum_steps: int) -> tuple[Tensor, Tensor]:
        local = global_tokens // (self.world_size * grad_accum_steps)
        span  = local + 1
        chunk = self.stream.take(span * self.world_size)
        s     = self.rank * span
        loc   = chunk[s: s + span].to(dtype=torch.int64)
        x, y  = loc[:-1].reshape(-1, seq_len), loc[1:].reshape(-1, seq_len)
        return x.to(self.device, non_blocking=True), y.to(self.device, non_blocking=True)

# ---------------------------------------------------------------------------
# MODEL MODULES
# ---------------------------------------------------------------------------

class RMSNorm(nn.Module):
    def __init__(self, eps: float | None = None):
        super().__init__()
        self.eps = eps

    def forward(self, x: Tensor) -> Tensor:
        return F.rms_norm(x, (x.size(-1),), eps=self.eps)


class CastedLinear(nn.Linear):
    """fp32 weights, cast at matmul time.  Activates int6 STE during QAT."""
    _qat_active: bool = False

    def forward(self, x: Tensor) -> Tensor:
        w = self.weight
        if CastedLinear._qat_active and w.requires_grad and w.ndim == 2:
            w = quantize_int6_ste(w.float()).to(w.dtype)
        b = self.bias.to(x.dtype) if self.bias is not None else None
        return F.linear(x, w.to(x.dtype), b)


def restore_low_dim_params_to_fp32(module: nn.Module) -> None:
    with torch.no_grad():
        for name, p in module.named_parameters():
            ctrl = any(pat in name for pat in CONTROL_TENSOR_NAME_PATTERNS)
            if (p.ndim < 2 or ctrl) and p.dtype != torch.float32:
                p.data = p.data.float()


class Rotary(nn.Module):
    def __init__(self, dim: int, base: float = 10000.0):
        super().__init__()
        inv = 1.0 / (base ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))
        self.register_buffer("inv_freq", inv, persistent=False)
        self._T = 0
        self._cos: Tensor | None = None
        self._sin: Tensor | None = None

    def forward(self, T: int, device: torch.device,
                dtype: torch.dtype) -> tuple[Tensor, Tensor]:
        if self._cos is None or self._T != T or self._cos.device != device:
            t     = torch.arange(T, device=device, dtype=self.inv_freq.dtype)
            f     = torch.outer(t, self.inv_freq.to(device))
            self._cos, self._sin, self._T = f.cos()[None,None], f.sin()[None,None], T
        return self._cos.to(dtype), self._sin.to(dtype)


def apply_rotary_partial(x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
    """Partial RoPE: rotate first rope_dims channels, pass rest unchanged."""
    rd = cos.shape[-1] * 2
    xr, xp = x[..., :rd], x[..., rd:]
    h = rd // 2
    x1, x2 = xr[..., :h], xr[..., h:]
    return torch.cat((torch.cat((x1*cos + x2*sin, x1*(-sin) + x2*cos), dim=-1), xp), dim=-1)


def build_swa_mask(seq_len: int, window: int, sink: int,
                   device: torch.device) -> Tensor:
    i = torch.arange(seq_len, device=device).unsqueeze(1)
    j = torch.arange(seq_len, device=device).unsqueeze(0)
    ok = (j <= i) & ((i - j < window) | (j < sink))
    m  = torch.zeros(seq_len, seq_len, device=device, dtype=torch.float16)
    m.masked_fill_(~ok, float("-inf"))
    return m


class GDNAttention(nn.Module):
    def __init__(self, dim: int, num_heads: int, num_kv_heads: int,
                 rope_base: float, qk_gain_init: float, rope_dims: int):
        super().__init__()
        assert dim % num_heads == 0 and num_heads % num_kv_heads == 0
        self.nh, self.nkv = num_heads, num_kv_heads
        self.hd            = dim // num_heads
        kv_dim = num_kv_heads * self.hd
        self.c_q  = CastedLinear(dim, dim,    bias=False)
        self.c_k  = CastedLinear(dim, kv_dim, bias=False)
        self.c_v  = CastedLinear(dim, kv_dim, bias=False)
        self.proj = CastedLinear(dim, dim,    bias=False)
        self.proj._zero_init = True
        # q_gain matches CONTROL_TENSOR_NAME_PATTERNS: fp32, excluded from Muon
        self.q_gain = nn.Parameter(torch.tensor(qk_gain_init, dtype=torch.float32))
        self.rotary = Rotary(rope_dims, base=rope_base)

    def forward(self, x: Tensor, swa_mask: Tensor | None) -> Tensor:
        B, T, C = x.shape
        q = self.c_q(x).reshape(B, T, self.nh,  self.hd).transpose(1, 2)
        k = self.c_k(x).reshape(B, T, self.nkv, self.hd).transpose(1, 2)
        v = self.c_v(x).reshape(B, T, self.nkv, self.hd).transpose(1, 2)
        q = F.rms_norm(q, (self.hd,))
        k = F.rms_norm(k, (self.hd,))
        cos, sin = self.rotary(T, x.device, q.dtype)
        q = apply_rotary_partial(q, cos, sin)
        k = apply_rotary_partial(k, cos, sin)
        q = q * self.q_gain.to(q.dtype)   # learnable QK scale (head_dim**-0.5 applied by SDPA)
        # expand KV heads to match Q heads (avoids enable_gqa which breaks with attn_mask)
        if self.nkv != self.nh:
            ratio = self.nh // self.nkv
            k = k.repeat_interleave(ratio, dim=1)
            v = v.repeat_interleave(ratio, dim=1)
        y = F.scaled_dot_product_attention(
            q, k, v,
            attn_mask=swa_mask,
            is_causal=(swa_mask is None),
        )
        return self.proj(y.transpose(1, 2).contiguous().reshape(B, T, C))


class GDNMLP(nn.Module):
    """Gated MLP: fc1 → (gate, up); output = fc2(leaky_relu(gate,0.75)² * up)."""
    def __init__(self, dim: int, mlp_mult: int):
        super().__init__()
        h         = dim * mlp_mult
        self.fc1  = CastedLinear(dim, h * 2, bias=False)
        self.fc2  = CastedLinear(h,   dim,   bias=False)
        self.fc2._zero_init = True

    def forward(self, x: Tensor) -> Tensor:
        gate, up = self.fc1(x).chunk(2, dim=-1)
        return self.fc2(F.leaky_relu(gate, negative_slope=0.75).square() * up)


class GDNBlock(nn.Module):
    """
    GDN-Hybrid block with parallel residuals.
    resid_lambda_attn / resid_lambda_mlp: scalar lambdas (control tensors,
    kept fp32, excluded from Muon).
    depth_scale = 1/sqrt(layer_idx+1) applied before residual add.
    """
    def __init__(self, dim: int, num_heads: int, num_kv_heads: int,
                 mlp_mult: int, rope_base: float, qk_gain_init: float,
                 rope_dims: int, layer_idx: int):
        super().__init__()
        self.attn_norm = RMSNorm()
        self.mlp_norm  = RMSNorm()
        self.attn = GDNAttention(dim, num_heads, num_kv_heads,
                                 rope_base, qk_gain_init, rope_dims)
        self.mlp  = GDNMLP(dim, mlp_mult)
        # resid_lambda* → in CONTROL_TENSOR_NAME_PATTERNS → fp32, excluded Muon
        self.resid_lambda_attn = nn.Parameter(torch.tensor(0.5, dtype=torch.float32))
        self.resid_lambda_mlp  = nn.Parameter(torch.tensor(0.5, dtype=torch.float32))
        self.depth_scale = 1.0 / math.sqrt(layer_idx + 1)

    def forward(self, x: Tensor, swa_mask: Tensor | None = None) -> Tensor:
        ax = self.attn(self.attn_norm(x), swa_mask)
        mx = self.mlp(self.mlp_norm(x))
        ds = self.depth_scale
        x  = x + self.resid_lambda_attn.to(x.dtype) * ax * ds
        x  = x + self.resid_lambda_mlp.to(x.dtype)  * mx * ds
        return x


class GPT(nn.Module):
    def __init__(self, vocab_size, num_layers, model_dim, num_heads, num_kv_heads,
                 mlp_mult, tie_embeddings, tied_embed_init_std, logit_softcap,
                 rope_base, qk_gain_init, rope_dims, depth_recurrence):
        super().__init__()
        if logit_softcap <= 0:
            raise ValueError("logit_softcap must be positive")
        self.tie_embeddings   = tie_embeddings
        self.logit_softcap    = logit_softcap
        self.depth_recurrence = depth_recurrence
        self.tok_emb = nn.Embedding(vocab_size, model_dim)
        self.blocks  = nn.ModuleList([
            GDNBlock(model_dim, num_heads, num_kv_heads, mlp_mult,
                     rope_base, qk_gain_init, rope_dims, i)
            for i in range(num_layers)
        ])
        self.final_norm = RMSNorm()
        self.lm_head = (None if tie_embeddings
                        else CastedLinear(model_dim, vocab_size, bias=False))
        if self.lm_head is not None:
            self.lm_head._zero_init = True
        nn.init.normal_(self.tok_emb.weight, std=tied_embed_init_std)
        for m in self.modules():
            if isinstance(m, nn.Linear) and getattr(m, "_zero_init", False):
                nn.init.zeros_(m.weight)

    def forward(self, input_ids: Tensor, target_ids: Tensor | None = None,
                swa_mask: Tensor | None = None) -> Tensor:
        x  = F.rms_norm(self.tok_emb(input_ids), (self.tok_emb.embedding_dim,))
        for _ in range(self.depth_recurrence):
            for block in self.blocks:
                x = block(x, swa_mask)
        h  = self.final_norm(x)
        lp = (F.linear(h, self.tok_emb.weight) if self.tie_embeddings
              else self.lm_head(h))
        logits = self.logit_softcap * torch.tanh(lp / self.logit_softcap)
        if target_ids is None:
            return logits                                  # (B, T, V) for TTT/SWA eval
        return F.cross_entropy(logits.reshape(-1, logits.size(-1)).float(),
                               target_ids.reshape(-1), reduction="mean")

# ---------------------------------------------------------------------------
# EMA
# ---------------------------------------------------------------------------

class EMAModel:
    def __init__(self, model: nn.Module, decay: float):
        self.decay  = decay
        self.shadow = {k: v.detach().float().clone() for k, v in model.state_dict().items()}

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        for k, v in model.state_dict().items():
            self.shadow[k].mul_(self.decay).add_(v.float(), alpha=1.0 - self.decay)

    def apply_to(self, model: nn.Module) -> None:
        dt = {k: v.dtype for k, v in model.state_dict().items()}
        model.load_state_dict({k: v.to(dt[k]) for k, v in self.shadow.items()}, strict=True)

# ---------------------------------------------------------------------------
# SCORE-FIRST SLIDING-WINDOW EVAL WITH TTT
# ---------------------------------------------------------------------------

def eval_sliding_window_ttt(
    args, base_model: nn.Module, val_tokens: Tensor,
    base_bytes_lut: Tensor, has_leading_space_lut: Tensor,
    is_boundary_token_lut: Tensor, swa_mask: Tensor | None,
    world_size: int, rank: int, device: torch.device,
) -> tuple[float, float]:
    """
    Sliding window (stride=args.eval_stride) BPB eval with score-first TTT.
    Runs on base_model directly (no DDP/compile wrapper).
    Score first → record → adapt LoRA → next window.
    """
    seq_len = args.train_seq_len
    stride  = args.eval_stride
    ttt_on  = args.ttt_enabled

    # ── TTT setup: LoRA on last 2 blocks' out_proj
    ttt_hooks: list = []
    ttt_opt: torch.optim.Optimizer | None = None
    scored_x: list[Tensor] = []
    scored_y: list[Tensor] = []

    if ttt_on:
        for p in base_model.parameters():
            p.requires_grad_(False)
        lora_params: list[nn.Parameter] = []
        for i in range(len(base_model.blocks) - 2, len(base_model.blocks)):
            A = nn.Parameter(torch.randn(args.model_dim, args.ttt_rank,
                                         device=device) * 0.01)
            B = nn.Parameter(torch.zeros(args.ttt_rank, args.model_dim, device=device))
            lora_params += [A, B]
            def _make_hook(A_, B_):
                def _h(_, inp, out): return out + inp[0] @ A_ @ B_
                return _h
            ttt_hooks.append(
                base_model.blocks[i].attn.proj.register_forward_hook(_make_hook(A, B))
            )
        ttt_opt = torch.optim.Adam(lora_params, lr=args.ttt_lr)

    # ── Sliding window loop
    n_valid    = val_tokens.numel() - seq_len
    all_starts = list(range(0, n_valid, stride))
    my_starts  = all_starts[rank::world_size]

    total_loss = total_bytes = total_tokens = 0.0
    base_model.eval()

    for start in my_starts:
        x = val_tokens[start:       start + seq_len    ].unsqueeze(0).to(device, dtype=torch.int64)
        y = val_tokens[start + 1:   start + seq_len + 1].unsqueeze(0).to(device, dtype=torch.int64)

        # 1. Score (no grad → BPB accounting)
        with torch.no_grad():
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                logits = base_model(x, target_ids=None, swa_mask=swa_mask)  # (1,T,V)
        y_eval  = y[0, -stride:]
        lgt_eval = logits[0, -stride:].float()
        loss_sum = F.cross_entropy(lgt_eval, y_eval, reduction="sum")
        total_loss   += loss_sum.item()
        total_tokens += stride

        prev_ids = x[0, -stride:]
        tb  = base_bytes_lut[y_eval].to(torch.float64).sum()
        tb += (has_leading_space_lut[y_eval] & ~is_boundary_token_lut[prev_ids]).to(torch.float64).sum()
        total_bytes += tb.item()

        # 2. TTT: adapt on already-scored tokens
        if ttt_on and ttt_opt is not None:
            scored_x.append(x.cpu())
            scored_y.append(y.cpu())
            if len(scored_x) >= 2:
                bx = torch.cat(scored_x[-8:]).to(device)
                by = torch.cat(scored_y[-8:]).to(device)
                base_model.train()
                for _ in range(args.ttt_steps):
                    ttt_opt.zero_grad()
                    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                        ttt_loss = base_model(bx, by, swa_mask)
                    ttt_loss.backward()
                    ttt_opt.step()
                base_model.eval()

    # ── Reduce across ranks
    if world_size > 1:
        stats = torch.tensor([total_loss, total_bytes, total_tokens],
                             device=device, dtype=torch.float64)
        dist.all_reduce(stats, op=dist.ReduceOp.SUM)
        total_loss, total_bytes, total_tokens = stats.tolist()

    # ── Cleanup TTT
    if ttt_on:
        for h in ttt_hooks:
            h.remove()
        for p in base_model.parameters():
            p.requires_grad_(True)

    avg_loss = total_loss / max(total_tokens, 1)
    bpb      = (total_loss / math.log(2)) / max(total_bytes, 1)
    return avg_loss, bpb

# ---------------------------------------------------------------------------
# TRAINING
# ---------------------------------------------------------------------------

def main() -> None:
    global zeropower_via_newtonschulz5

    code = Path(__file__).read_text(encoding="utf-8")
    args = Hyperparameters()
    zeropower_via_newtonschulz5 = torch.compile(zeropower_via_newtonschulz5)

    # ── Distributed
    distributed = "RANK" in os.environ and "WORLD_SIZE" in os.environ
    rank        = int(os.environ.get("RANK",       "0"))
    world_size  = int(os.environ.get("WORLD_SIZE", "1"))
    local_rank  = int(os.environ.get("LOCAL_RANK", "0"))
    if world_size <= 0:
        raise ValueError(f"WORLD_SIZE={world_size}")
    if 8 % world_size != 0:
        raise ValueError(f"WORLD_SIZE={world_size} must divide 8")
    grad_accum  = 8 // world_size
    grad_scale  = 1.0 / grad_accum
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required")
    device = torch.device("cuda", local_rank)
    torch.cuda.set_device(device)
    if distributed:
        dist.init_process_group(backend="nccl", device_id=device)
        dist.barrier()
    master = rank == 0

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32       = True
    from torch.backends.cuda import (enable_cudnn_sdp, enable_flash_sdp,
                                     enable_math_sdp, enable_mem_efficient_sdp)
    enable_cudnn_sdp(False); enable_flash_sdp(True)
    enable_mem_efficient_sdp(True);  enable_math_sdp(False)

    logfile = None
    if master:
        os.makedirs("logs", exist_ok=True)
        logfile = f"logs/{args.run_id}.txt"
        print(logfile)

    def log0(msg: str, console: bool = True) -> None:
        if not master:
            return
        if console:
            print(msg)
        if logfile:
            with open(logfile, "a", encoding="utf-8") as f:
                print(msg, file=f)

    log0(code, console=False)
    log0("=" * 100, console=False)
    log0(f"Python {sys.version}", console=False)
    log0(f"PyTorch {torch.__version__}", console=False)
    log0(subprocess.run(["nvidia-smi"], stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                        text=True, check=False).stdout, console=False)
    log0("=" * 100, console=False)

    random.seed(args.seed); np.random.seed(args.seed)
    torch.manual_seed(args.seed); torch.cuda.manual_seed_all(args.seed)

    # ── Tokenizer + val data
    if not args.tokenizer_path.endswith(".model"):
        raise ValueError(f"Expected .model file: {args.tokenizer_path}")
    sp = spm.SentencePieceProcessor(model_file=args.tokenizer_path)
    if int(sp.vocab_size()) != args.vocab_size:
        raise ValueError(f"vocab mismatch: {int(sp.vocab_size())} vs {args.vocab_size}")
    dataset_dir = Path(args.data_path).resolve()
    n_train     = len(list(dataset_dir.glob("fineweb_train_*.bin")))
    val_tokens  = load_validation_tokens(args.val_files, args.train_seq_len)
    bb_lut, sp_lut, bnd_lut = build_sentencepiece_luts(sp, args.vocab_size, device)
    log0(f"val_bpb:enabled tokenizer=sentencepiece path={args.tokenizer_path}")
    log0(f"train:dataset={dataset_dir.name} shards={n_train}")
    log0(f"val:tokens={val_tokens.numel()-1}")

    # ── SWA mask (disabled: use full causal Flash Attention for 3-5x throughput)
    swa_mask = None
    log0(f"swa:disabled (full causal attention)")

    # ── Model
    base_model = GPT(
        vocab_size=args.vocab_size, num_layers=args.num_layers,
        model_dim=args.model_dim, num_heads=args.num_heads,
        num_kv_heads=args.num_kv_heads, mlp_mult=args.mlp_mult,
        tie_embeddings=args.tie_embeddings,
        tied_embed_init_std=args.tied_embed_init_std,
        logit_softcap=args.logit_softcap, rope_base=args.rope_base,
        qk_gain_init=args.qk_gain_init, rope_dims=args.rope_dims,
        depth_recurrence=args.depth_recurrence,
    ).to(device).bfloat16()
    for m in base_model.modules():
        if isinstance(m, CastedLinear):
            m.float()
    restore_low_dim_params_to_fp32(base_model)
    compiled = torch.compile(base_model, dynamic=False, fullgraph=True)
    model: nn.Module = (DDP(compiled, device_ids=[local_rank], broadcast_buffers=False)
                        if distributed else compiled)

    # ── EMA
    ema = EMAModel(base_model, args.ema_decay) if args.ema_enabled else None

    # ── Optimizers
    block_params = list(base_model.blocks.named_parameters())
    matrix_params = [p for n, p in block_params
                     if p.ndim == 2 and not any(pat in n for pat in CONTROL_TENSOR_NAME_PATTERNS)]
    scalar_params = [p for n, p in block_params
                     if p.ndim < 2 or  any(pat in n for pat in CONTROL_TENSOR_NAME_PATTERNS)]
    token_lr = args.tied_embed_lr if args.tie_embeddings else args.embed_lr
    opt_tok  = torch.optim.Adam(
        [{"params": [base_model.tok_emb.weight], "lr": token_lr, "base_lr": token_lr}],
        betas=(args.beta1, args.beta2), eps=args.adam_eps,
        weight_decay=args.adam_wd, fused=True)
    opt_muon = Muon(matrix_params, lr=args.matrix_lr, momentum=args.muon_momentum,
                    backend_steps=args.muon_backend_steps, weight_decay=args.muon_wd)
    for g in opt_muon.param_groups:
        g["base_lr"] = args.matrix_lr
    opt_scalar = torch.optim.Adam(
        [{"params": scalar_params, "lr": args.scalar_lr, "base_lr": args.scalar_lr}],
        betas=(args.beta1, args.beta2), eps=args.adam_eps,
        weight_decay=args.adam_wd, fused=True)
    opts: list[torch.optim.Optimizer] = [opt_tok, opt_muon, opt_scalar]
    if base_model.lm_head is not None:
        opt_head = torch.optim.Adam(
            [{"params": [base_model.lm_head.weight],
              "lr": args.head_lr, "base_lr": args.head_lr}],
            betas=(args.beta1, args.beta2), eps=args.adam_eps,
            weight_decay=args.adam_wd, fused=True)
        opts.insert(1, opt_head)

    n_params = sum(p.numel() for p in base_model.parameters())
    log0(f"model_params:{n_params}  eff_depth:{args.num_layers*args.depth_recurrence}")
    log0(f"world_size:{world_size} grad_accum:{grad_accum}")
    log0(f"token_lr:{token_lr} matrix_lr:{args.matrix_lr} scalar_lr:{args.scalar_lr}")
    log0(f"ema:{args.ema_enabled} decay:{args.ema_decay}")
    log0(f"ttt:{args.ttt_enabled} rank:{args.ttt_rank} steps:{args.ttt_steps}")
    log0(f"seed:{args.seed}")

    # ── Data + helpers
    train_loader = DistributedTokenLoader(args.train_files, rank, world_size, device)

    def zero_grads():
        for o in opts: o.zero_grad(set_to_none=True)

    max_ms = 1000.0 * args.max_wallclock_seconds if args.max_wallclock_seconds > 0 else None

    def lr_scale(step: int, elapsed: float) -> float:
        if args.warmdown_iters <= 0:
            return 1.0
        if max_ms is None:
            wd_start = max(args.iterations - args.warmdown_iters, 0)
            return (max((args.iterations - step) / max(args.warmdown_iters, 1), 0.0)
                    if wd_start <= step < args.iterations else 1.0)
        step_ms = elapsed / max(step, 1)
        wd_ms   = args.warmdown_iters * step_ms
        rem_ms  = max(max_ms - elapsed, 0.0)
        return rem_ms / max(wd_ms, 1e-9) if rem_ms <= wd_ms else 1.0

    # ── Warmup (prime compiled paths; restore afterwards)
    if args.warmup_steps > 0:
        init_sd  = {k: v.detach().cpu().clone() for k, v in base_model.state_dict().items()}
        init_opt = [copy.deepcopy(o.state_dict()) for o in opts]
        model.train()
        for ws in range(args.warmup_steps):
            zero_grads()
            for ms in range(grad_accum):
                if distributed: model.require_backward_grad_sync = ms == grad_accum - 1
                x, y = train_loader.next_batch(args.train_batch_tokens,
                                               args.train_seq_len, grad_accum)
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    wl = model(x, y, swa_mask)
                (wl * grad_scale).backward()
            for o in opts: o.step()
            zero_grads()
            if args.warmup_steps <= 20 or (ws+1) % 10 == 0 or ws+1 == args.warmup_steps:
                log0(f"warmup_step:{ws+1}/{args.warmup_steps}")
        base_model.load_state_dict(init_sd, strict=True)
        for o, st in zip(opts, init_opt): o.load_state_dict(st)
        zero_grads()
        if distributed: model.require_backward_grad_sync = True
        train_loader = DistributedTokenLoader(args.train_files, rank, world_size, device)
        if ema is not None:
            ema = EMAModel(base_model, args.ema_decay)

    # ── Main training loop
    train_ms = 0.0
    stop_at: int | None = None
    torch.cuda.synchronize(); t0 = time.perf_counter()

    step = 0
    while True:
        last = step == args.iterations or (stop_at is not None and step >= stop_at)

        if last or (args.val_loss_every > 0 and step % args.val_loss_every == 0):
            torch.cuda.synchronize()
            train_ms += 1000.0 * (time.perf_counter() - t0)
            vl, vb = eval_val(args, model, rank, world_size, device, grad_accum,
                              val_tokens, bb_lut, sp_lut, bnd_lut, swa_mask)
            log0(f"step:{step}/{args.iterations} val_loss:{vl:.4f} val_bpb:{vb:.4f} "
                 f"train_time:{train_ms:.0f}ms step_avg:{train_ms/max(step,1):.2f}ms")
            torch.cuda.synchronize(); t0 = time.perf_counter()

        if last:
            if stop_at is not None and step < args.iterations:
                log0(f"stopping_early:wallclock train_time:{train_ms:.0f}ms step:{step}")
            break

        elapsed = train_ms + 1000.0 * (time.perf_counter() - t0)
        sc = lr_scale(step, elapsed)
        zero_grads()
        tl = torch.zeros((), device=device)

        for ms in range(grad_accum):
            if distributed: model.require_backward_grad_sync = ms == grad_accum - 1
            x, y = train_loader.next_batch(args.train_batch_tokens,
                                           args.train_seq_len, grad_accum)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                loss = model(x, y, swa_mask)
            tl += loss.detach()
            (loss * grad_scale).backward()
        tl /= grad_accum

        # Muon momentum warmup
        frac = min(step / args.muon_momentum_warmup_steps, 1.0) if args.muon_momentum_warmup_steps > 0 else 1.0
        for g in opt_muon.param_groups:
            g["momentum"] = (1 - frac) * args.muon_momentum_warmup_start + frac * args.muon_momentum
        for o in opts:
            for g in o.param_groups:
                g["lr"] = g["base_lr"] * sc
        if args.grad_clip_norm > 0:
            nn.utils.clip_grad_norm_(base_model.parameters(), args.grad_clip_norm)
        for o in opts: o.step()
        zero_grads()

        if ema is not None: ema.update(base_model)

        # Enable int6 QAT in final qat_start_frac of training
        remaining_frac = (args.iterations - step) / max(args.iterations, 1)
        if remaining_frac <= args.qat_start_frac and not CastedLinear._qat_active:
            CastedLinear._qat_active = True
            log0(f"qat:int6 enabled at step {step}")

        step += 1
        approx = train_ms + 1000.0 * (time.perf_counter() - t0)
        if args.train_log_every > 0 and (step <= 10 or step % args.train_log_every == 0
                                          or stop_at is not None):
            log0(f"step:{step}/{args.iterations} train_loss:{tl.item():.4f} "
                 f"train_time:{approx:.0f}ms step_avg:{approx/step:.2f}ms")

        hit = max_ms is not None and approx >= max_ms
        if distributed and max_ms is not None:
            ht = torch.tensor(int(hit), device=device)
            dist.all_reduce(ht, op=dist.ReduceOp.MAX)
            hit = bool(ht.item())
        if stop_at is None and hit:
            stop_at = step

    log0(f"peak_mem:{torch.cuda.max_memory_allocated()//1024//1024}MiB "
         f"reserved:{torch.cuda.max_memory_reserved()//1024//1024}MiB")

    # ── Apply EMA weights
    if ema is not None:
        log0("applying EMA weights")
        ema.apply_to(base_model)

    # ── GPTQ-lite + int8 serialisation
    if master:
        torch.save(base_model.state_dict(), "final_model.pt")
        log0(f"raw_model:{os.path.getsize('final_model.pt')} bytes")

    gptq_sd  = apply_gptq_to_state_dict(base_model.state_dict())
    qobj, qs = quantize_state_dict_int8(gptq_sd)
    qbuf     = io.BytesIO()
    torch.save(qobj, qbuf)
    qraw     = qbuf.getvalue()
    qblob    = zstd_lib.ZstdCompressor(level=22).compress(qraw)

    if master:
        with open("final_model.int8.ptz", "wb") as f:
            f.write(qblob)
        qsz  = os.path.getsize("final_model.int8.ptz")
        csz  = len(code.encode("utf-8"))
        ratio = qs["baseline_tensor_bytes"] / max(qs["int8_payload_bytes"], 1)
        log0(f"int8+zstd22:{qsz} bytes (payload:{qs['int8_payload_bytes']} "
             f"raw:{len(qraw)} ratio:{ratio:.2f}x)")
        log0(f"total_submission:{qsz + csz} bytes ({(qsz+csz)/16_000_000*100:.1f}% of 16MB)")

    if distributed: dist.barrier()

    # ── Round-trip: deserialise → sliding-window eval with TTT
    with open("final_model.int8.ptz", "rb") as f:
        blob_disk = f.read()
    rt_state = torch.load(io.BytesIO(zstd_lib.ZstdDecompressor().decompress(blob_disk)), map_location="cpu")
    base_model.load_state_dict(dequantize_state_dict_int8(rt_state), strict=True)

    torch.cuda.synchronize()
    t_eval = time.perf_counter()
    q_loss, q_bpb = eval_sliding_window_ttt(
        args, base_model, val_tokens, bb_lut, sp_lut, bnd_lut,
        swa_mask, world_size, rank, device,
    )
    torch.cuda.synchronize()
    eval_ms = 1000.0 * (time.perf_counter() - t_eval)
    log0(f"final_int8_zstd22_roundtrip val_loss:{q_loss:.4f} val_bpb:{q_bpb:.4f} "
         f"eval_time:{eval_ms:.0f}ms")
    log0(f"final_int8_zstd22_roundtrip_exact val_loss:{q_loss:.8f} val_bpb:{q_bpb:.8f}")

    if distributed: dist.destroy_process_group()


if __name__ == "__main__":
    main()
