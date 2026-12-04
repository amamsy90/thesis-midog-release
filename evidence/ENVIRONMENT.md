# Software environment of the reported runs

Recorded in the project files:

- Machine: Ubuntu training laptop, one NVIDIA RTX 5090 (compute capability sm_120)
  (`docs/week8/week8_data_technical_note.md`).
- Python 3.12 in a `uv` virtual environment (`.venv`); project dependencies in `pyproject.toml` / `uv.lock`.
- PyTorch 2.14.1+cu130, torchvision 0.29.1+cu130 (recorded in the RetinaNet `run_manifest.json` files).
- Mixed precision: bf16 autocast for training and inference.
- Official-style evaluation: separate CPU environment, Python 3.12, torch 2.14.1 (CPU), torchmetrics 1.9.0,
  evalutils 0.5.0, numpy 2.3.5 (`docs/week9/official_eval/README.md`).

Still to add from the training laptop: the NVIDIA driver, CUDA runtime, cuDNN and OS versions, and the full
package list. Run this from the repository root:

```
nvidia-smi > evidence/env_record.txt
lsb_release -a >> evidence/env_record.txt
.venv/bin/python -c "import torch,torchvision;print(torch.__version__,torchvision.__version__,torch.version.cuda,torch.backends.cudnn.version(),torch.cuda.get_device_name())" >> evidence/env_record.txt
uv pip freeze >> evidence/env_record.txt
```
