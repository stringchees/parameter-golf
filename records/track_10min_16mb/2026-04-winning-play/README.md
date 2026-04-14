# Parameter Golf Submission — track_10min_16mb

**Track:** `track_10min_16mb` — best BPB in 10 minutes on 8×H100s, artifact ≤ 16 MB

| Metric | Value |
|--------|-------|
| `val_bpb` | **2.8338** (8×H100 SXM, 10 min) |
| Artifact size | 57.9 KB (0.36% of 16 MB budget) |
| Training tokens | ~2.25B |
| Author | Vasilisa ([@stringchees](https://github.com/stringchees)) |

## Approach

GDN-Hybrid architecture with parallel attention+MLP branches and learned scalar residual lambdas. Full causal Flash Attention (SWA mask removed for 3× throughput gain). 11 layers, model_dim=576, 8 heads / 4 KV heads (GQA with manual KV expansion). Partial RoPE (16/64 dims), gated MLP with LeakyReLU(0.75)², per-block scalar QK gain (init 5.25), logit softcap 30.0, depth-aware residual scale 1/√(layer_idx+1). Muon optimizer (momentum 0.92→0.99 warmup) + Adam for embeddings/scalars. EMA decay=0.997. GPTQ-lite post-training clip search (5 percentiles). int8+zstd-22 serialisation (57.9 KB artifact). SP8192 tokenizer.

## Techniques (14)

1. GDN-Hybrid blocks with learned scalar `resid_lambda_attn` / `resid_lambda_mlp`
2. Full causal Flash Attention (no SWA mask — 3× throughput vs custom additive mask)
3. Parallel residuals (attn+MLP see same normed input)
4. Partial RoPE — first 16 of 64 head dims
5. Gated MLP with LeakyReLU(0.75)² activation
6. Per-block scalar QK gain init 5.25
7. Logit softcap 30.0
8. Depth-aware residual scale 1/√(layer\_idx+1)
9. GPTQ-lite post-training clip search (5 percentiles)
10. EMA decay=0.997
11. Parallel Muon momentum=0.99 warmed from 0.92
12. Adam for embeddings/scalars, wd=0.04
13. SP8192 tokenizer
14. int8+zstd-22 serialisation

## Full Run (8×H100)

```bash
RUN_ID=winning_play_v5 \
DATA_PATH=./data/datasets/fineweb10B_sp8192 \
TOKENIZER_PATH=./data/tokenizers/fineweb_8192_bpe.model \
VOCAB_SIZE=8192 \
MAX_WALLCLOCK_SECONDS=600 \
DEPTH_RECURRENCE=1 \
WARMDOWN_ITERS=175 \
TTT_ENABLED=0 \
EVAL_STRIDE=512 \
TRAIN_BATCH_TOKENS=786432 \
torchrun --standalone --nproc_per_node=8 \
  records/track_10min_16mb/2026-04-winning-play/train_gpt.py
```

SP8192 data: `kevclark/parameter-golf` on HuggingFace (32+ shards from `datasets/datasets/fineweb10B_sp8192/`).

## Requirements

```
torch>=2.8.0
sentencepiece>=0.1.99
numpy>=1.24.0
zstandard>=0.22.0
```
