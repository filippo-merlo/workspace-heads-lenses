"""The study settings, read from ``configs/study.yaml``.

The YAML file is the only place where settings live. Code takes them from the dict this
module returns and keeps no defaults of its own, so a missing key fails at once.
"""

from __future__ import annotations

from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
STUDY_CONFIG = REPO_ROOT / "configs" / "study.yaml"


def load_config(path: Path = STUDY_CONFIG) -> dict:
    """The study settings as a nested dict."""
    with open(path) as handle:
        config = yaml.safe_load(handle)
    for section in ("model", "fit", "jpp", "items", "editing", "fit_check"):
        if section not in config:
            raise KeyError(f"{path} has no section {section!r}")
    return config
