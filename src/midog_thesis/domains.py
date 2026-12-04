"""MIDOG++ domain definitions (tumor-type domains from the Scientific Data paper).

Reference: Aubreville et al., MIDOG++ (Scientific Data, 2023).
503 cases across 7 domains; 11,937 mitotic figures.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable


@dataclass(frozen=True)
class Domain:
    id: str
    paper_id: int
    species: str
    tumor_type: str
    n_cases: int


# Ordered as in MIDOG++ Table 1 (tumor-type domains 1–7).
MIDOGPP_DOMAINS: tuple[Domain, ...] = (
    Domain("breast_carcinoma", 1, "human", "breast carcinoma", 150),
    Domain("lung_carcinoma", 2, "canine", "lung carcinoma", 44),
    Domain("lymphosarcoma", 3, "canine", "lymphosarcoma", 55),
    Domain("cutaneous_mast_cell_tumor", 4, "canine", "cutaneous mast cell tumor", 50),
    Domain("neuroendocrine_tumor", 5, "human", "neuroendocrine tumor", 55),
    Domain("soft_tissue_sarcoma", 6, "canine", "(sub)cutaneous soft tissue sarcoma", 100),
    Domain("melanoma", 7, "human", "cutaneous melanoma", 49),
)

DOMAIN_IDS: tuple[str, ...] = tuple(d.id for d in MIDOGPP_DOMAINS)

EXPECTED_TOTAL_CASES = 503


def get_domain(domain_id: str) -> Domain:
    for d in MIDOGPP_DOMAINS:
        if d.id == domain_id or str(d.paper_id) == domain_id:
            return d
    raise KeyError(f"Unknown MIDOG++ domain: {domain_id!r}. Known: {list(DOMAIN_IDS)}")


def leave_one_domain_out(target: str) -> tuple[Domain, list[Domain]]:
    """Return (target_domain, source_domains) for LODO splits."""
    target_domain = get_domain(target)
    sources = [d for d in MIDOGPP_DOMAINS if d.id != target_domain.id]
    return target_domain, sources


def validate_case_counts(domains: Iterable[Domain] = MIDOGPP_DOMAINS) -> int:
    total = sum(d.n_cases for d in domains)
    if total != EXPECTED_TOTAL_CASES:
        raise ValueError(
            f"Domain case counts sum to {total}, expected {EXPECTED_TOTAL_CASES}"
        )
    return total
