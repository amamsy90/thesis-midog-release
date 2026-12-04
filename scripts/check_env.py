#!/usr/bin/env python3
"""CPU-safe environment check for the MIDOG++ thesis project.

Reports Python, optional PyTorch, and CUDA capability without assuming a GPU.
On AMD Windows (this machine): expect CPU-only.
On NVIDIA Ubuntu laptop: expect CUDA + get_device_capability().
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

# Allow running without install: add src/ to path
_ROOT = Path(__file__).resolve().parents[1]
_SRC = _ROOT / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from midog_thesis.device import get_device_capability  # noqa: E402
from midog_thesis.domains import EXPECTED_TOTAL_CASES, MIDOGPP_DOMAINS, validate_case_counts  # noqa: E402
from midog_thesis.paths import ensure_layout  # noqa: E402


def main() -> int:
    print("=== thesis-midog check_env ===")
    print(f"repo_root: {_ROOT}")

    layout = ensure_layout()
    print("layout:")
    for k, p in layout.items():
        exists = p.exists()
        print(f"  {k}: {p}  [{'ok' if exists else 'MISSING'}]")

    total = validate_case_counts()
    print(f"MIDOG++ domains: {len(MIDOGPP_DOMAINS)} (cases sum={total}, expected={EXPECTED_TOTAL_CASES})")
    for d in MIDOGPP_DOMAINS:
        print(f"  [{d.paper_id}] {d.id}: {d.tumor_type} ({d.species}), n_cases={d.n_cases}")

    cap = get_device_capability()
    print("device_capability:")
    print(json.dumps(cap.to_dict(), indent=2))

    if not cap.cuda_available:
        print(
            "\nRESULT: CPU-only. Safe for scaffolding, dataset verify stubs, and docs.\n"
            "GPU training / UNI feature extraction: use the NVIDIA Ubuntu laptop "
            "(see docs/NVIDIA_LAPTOP_HANDOFF.md)."
        )
    else:
        print(
            f"\nRESULT: CUDA available - {cap.cuda_device_name} "
            f"capability={cap.cuda_capability}. Proceed with CUDA PyTorch install notes."
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
