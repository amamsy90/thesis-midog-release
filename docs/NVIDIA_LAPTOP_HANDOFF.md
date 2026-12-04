# NVIDIA Ubuntu laptop handoff

Exact steps once the NVIDIA Ubuntu machine is ready. This AMD Windows PC has **no CUDA** — do not expect GPU training here.

## 0) Prerequisites on the laptop
- Ubuntu (or similar) with working NVIDIA driver
- Confirm GPU:
  ```bash
  nvidia-smi
  ```
- Note the CUDA driver version shown by `nvidia-smi` (top-right). Pick a PyTorch wheel that matches (e.g. cu124 / cu126 / cu128 — **check current pytorch.org matrix**; do not guess).
- Disk: ≥ ~100 GB free (MIDOG++ ~65 GB + caches + env)
- Tools: `git`, `curl`, `uv` (https://docs.astral.sh/uv/), Python 3.12 via uv

## 1) Clone this repository
```bash
git clone https://github.com/amamsy90/thesis-midog-release.git
# or: git clone git@github.com:amamsy90/thesis-midog-release.git
cd thesis-midog-release
```

If you only have a USB / zip of this tree, copy it over and `git status` to confirm.

## 2) Create the env (uv + Python 3.12)
```bash
uv python install 3.12
uv venv --python 3.12 .venv
source .venv/bin/activate

# Project deps (no torch yet)
uv sync

# OR editable install:
# uv pip install -e ".[dev,tracking]"
```

## 3) Install PyTorch **with CUDA** (laptop only)
Visit https://pytorch.org/get-started/locally/ and use the selector for your CUDA version, e.g.:
```bash
# EXAMPLE only — replace cuXXX with the index that matches nvidia-smi / pytorch.org
uv pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
```
CPU wheel on the laptop is wrong for training:
```bash
# Do NOT use this on the NVIDIA laptop for training:
# uv pip install torch --index-url https://download.pytorch.org/whl/cpu
```

## 4) Verify compute (do not invent capability)
```bash
python scripts/check_env.py
# Expect cuda_available=true and a real (major, minor) capability tuple.
# Plan target was sm_120 (RTX 50-class); record whatever this laptop actually reports.
```

## 5) MIDOG++ data (~65 GB)
Prefer downloading **on the laptop** (or an external drive you keep with it):
```bash
python scripts/setup_data.py
# annotations land at data/raw/annotations/MIDOG++.json and MIDOG++.sqlite
# (src/midog_thesis/paths.py). Upstream names MIDOGpp.json / .sqlite are renamed.
python scripts/setup_data.py --no-download   # check what is already on disk
```
`scripts/download_midogpp.md` is the manual fallback if figshare has to be fetched by hand.

## 6) UNI / UNI2-h weights (gated)
Only needed for the optional UNI2-h ablation (not part of the current protocol). Request access to the gated model on Hugging Face, then:
```bash
huggingface-cli login
# or: python -c "from huggingface_hub import login; login()"
```
Do not commit weights or HF tokens.

## 7) Next steps
Follow the run order in `README.md` and the protocol in `docs/PROTOCOL.md`.

## Do not
- Mix conda and uv torch builds
- Claim F1/AP before eval code exists
- Sync `data/raw` to a cloud-sync folder or commit it to git
