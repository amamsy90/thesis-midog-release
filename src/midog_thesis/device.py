"""Device / compute capability helpers (CPU-safe; CUDA optional)."""

from __future__ import annotations

import platform
import sys
from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class DeviceCapability:
    """Runtime compute snapshot. Never invents a GPU when none exists."""

    python_version: str
    platform: str
    machine: str
    torch_installed: bool
    torch_version: str | None
    cuda_available: bool
    cuda_device_count: int
    cuda_device_name: str | None
    cuda_capability: tuple[int, int] | None
    recommended_device: str  # "cuda" | "cpu"
    notes: str

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        if self.cuda_capability is not None:
            d["cuda_capability"] = list(self.cuda_capability)
        return d


def get_device_capability() -> DeviceCapability:
    """Detect torch/CUDA if present; otherwise report CPU-only clearly."""
    torch_installed = False
    torch_version: str | None = None
    cuda_available = False
    cuda_device_count = 0
    cuda_device_name: str | None = None
    cuda_capability: tuple[int, int] | None = None
    notes_parts: list[str] = []

    try:
        import torch  # type: ignore

        torch_installed = True
        torch_version = getattr(torch, "__version__", "unknown")
        cuda_available = bool(torch.cuda.is_available())
        if cuda_available:
            cuda_device_count = int(torch.cuda.device_count())
            cuda_device_name = torch.cuda.get_device_name(0)
            major, minor = torch.cuda.get_device_capability(0)
            cuda_capability = (int(major), int(minor))
            notes_parts.append(
                f"CUDA available: {cuda_device_name} capability sm_{major}{minor}."
            )
        else:
            notes_parts.append(
                "PyTorch is installed but torch.cuda.is_available() is False "
                "(CPU-only build or no NVIDIA driver/GPU)."
            )
    except ImportError:
        notes_parts.append(
            "PyTorch is not installed. On the NVIDIA Ubuntu laptop, install a CUDA "
            "build (see docs/NVIDIA_LAPTOP_HANDOFF.md). On this AMD Windows PC, "
            "optional CPU wheels are fine for import smoke tests only."
        )

    recommended = "cuda" if cuda_available else "cpu"
    if not cuda_available:
        notes_parts.append(
            "Recommended device: cpu. Do not claim GPU training works on this machine."
        )

    return DeviceCapability(
        python_version=sys.version.split()[0],
        platform=platform.platform(),
        machine=platform.machine(),
        torch_installed=torch_installed,
        torch_version=torch_version,
        cuda_available=cuda_available,
        cuda_device_count=cuda_device_count,
        cuda_device_name=cuda_device_name,
        cuda_capability=cuda_capability,
        recommended_device=recommended,
        notes=" ".join(notes_parts),
    )


def main_check_env() -> None:
    """CLI entry used by `midog-check-env` / scripts/check_env.py."""
    from rich.console import Console
    from rich.table import Table

    cap = get_device_capability()
    console = Console()
    table = Table(title="MIDOG thesis - compute check")
    table.add_column("Field", style="cyan")
    table.add_column("Value")
    for k, v in cap.to_dict().items():
        table.add_row(k, str(v))
    console.print(table)
    if not cap.cuda_available:
        console.print(
            "[yellow]CPU-only path active.[/yellow] GPU training waits for the NVIDIA Ubuntu laptop."
        )
    raise SystemExit(0)


if __name__ == "__main__":
    main_check_env()

