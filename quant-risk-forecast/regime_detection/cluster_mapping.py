"""
Regime → expert mapping.

Automatically maps *N* discovered regimes into three expert groups
(Bull / Bear / Crisis) by ranking regimes by average return.

The mapping is fully configurable and saved to ``cluster_mapping.json``.
"""

import json
import logging
import os
from typing import Any, Dict, List

import numpy as np
import pandas as pd

from regime_detection import config

logger = logging.getLogger("quant_risk.regime.cluster_mapping")

# Human-readable regime labels (assigned after sorting by avg return)
_DEFAULT_REGIME_NAMES = [
    "crisis",
    "bear",
    "recovery",
    "weak_bull",
    "strong_bull",
]


def build_cluster_mapping(
    regime_statistics: Dict[str, Any],
) -> Dict[str, Any]:
    """
    Map discovered regimes to expert groups based on average return.

    Regimes are sorted by ``avg_return`` (ascending).  The lowest-return
    regime is mapped to **crisis**, the second-lowest to **bear**, and
    the remaining regimes to **bull**.

    Args:
        regime_statistics: Output of ``compute_regime_statistics``.

    Returns:
        Mapping dictionary:

        .. code-block:: python

            {
                "regime_to_expert": {"0": "bull", "3": "bear", "4": "crisis"},
                "expert_names": ["bull", "bear", "crisis"],
                "regime_names": {"0": "strong_bull", ...},
            }
    """
    n_regimes = regime_statistics["n_regimes"]
    regimes = regime_statistics["regimes"]

    def _get_avg_return(rid):
        val = regimes[rid].get("avg_return", 0.0)
        if val is None or pd.isna(val) or np.isnan(val):
            return 0.0
        return float(val)

    # Sort regime IDs by average return (ascending → worst first)
    sorted_ids = sorted(
        regimes.keys(),
        key=_get_avg_return,
    )

    # Assign human-readable names
    regime_names: Dict[str, str] = {}
    name_pool = list(_DEFAULT_REGIME_NAMES)
    # Pad or trim the name pool to match n_regimes
    while len(name_pool) < n_regimes:
        name_pool.insert(-1, f"regime_{len(name_pool)}")
    name_pool = name_pool[:n_regimes]

    for i, rid in enumerate(sorted_ids):
        regime_names[rid] = name_pool[i]

    # Map to expert groups:
    #   index 0 (lowest return) → crisis
    #   index 1                 → bear
    #   indices 2..N            → bull
    regime_to_expert: Dict[str, str] = {}
    for i, rid in enumerate(sorted_ids):
        if i == 0:
            regime_to_expert[rid] = "crisis"
        elif i == 1:
            regime_to_expert[rid] = "bear"
        else:
            regime_to_expert[rid] = "bull"

    mapping = {
        "regime_to_expert": regime_to_expert,
        "expert_names": list(config.EXPERT_NAMES),
        "regime_names": regime_names,
    }

    logger.info("Regime → expert mapping:")
    for rid in sorted_ids:
        logger.info(
            f"  Regime {rid} ({regime_names[rid]}) → {regime_to_expert[rid]}"
        )

    return mapping


def save_cluster_mapping(
    mapping: Dict[str, Any],
    output_dir: str = None,
) -> str:
    """
    Save the cluster mapping to JSON.

    Args:
        mapping: Output of ``build_cluster_mapping``.
        output_dir: Directory to save. Defaults to ``config.OUTPUT_DIR``.

    Returns:
        Path to the saved file.
    """
    output_dir = output_dir or config.OUTPUT_DIR
    os.makedirs(output_dir, exist_ok=True)

    filepath = os.path.join(output_dir, "cluster_mapping.json")
    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(mapping, f, indent=2)

    logger.info(f"Cluster mapping saved: {filepath}")
    return filepath


def load_cluster_mapping(filepath: str) -> Dict[str, Any]:
    """Load a previously saved cluster mapping."""
    with open(filepath, "r", encoding="utf-8") as f:
        return json.load(f)
