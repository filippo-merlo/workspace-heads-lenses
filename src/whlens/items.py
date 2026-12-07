"""The reading items: loading, candidate tokens, readout positions, the correctness
rule, Readout Filtering and the dev/test split.

The five reading sets (multihop, multilingual, typo, association, poetry) and the
two-hop editing prompts are the files released by Gurnee et al. (2026), copied into
``data/items`` with their SHA-256 in ``data/items/SOURCES.md``.

* **Readout position.** The last prompt token; for poetry the last token whose decoded
  text holds a newline (the end of the couplet's first line).
* **Candidate tokens.** An intermediate is scored at the best rank among its
  single-token forms: with and without a leading space, in its own casing, capitalized
  and in lower case. An intermediate with no single-token form is dropped and logged;
  an item with none left is dropped.
* **Correctness.** Multihop and multilingual are graded against ``target``, poetry
  against its first intermediate (the rhyme word); association and typo pose no question
  and are always kept. The model's greedy next token, without leading whitespace, must be
  non-empty and the start of the expected answer.
* **Readout Filtering.** Every token whose decoded text has no letter or digit is removed
  from the ranking, except the candidate tokens of the items, so no intermediate becomes
  unrankable.
* **Split.** Within each set, ``max(1, floor(dev_fraction * n))`` items go to dev. One
  ``numpy.random.default_rng(seed)`` serves all sets in sorted name order. Items listed in
  ``never_dev`` (the multihop items that ask the same question as a two-hop editing
  prompt) are never
  drawn for dev; the dev share is still taken from the set's full count.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from whlens.config import REPO_ROOT

logger = logging.getLogger(__name__)

ITEMS_DIR = REPO_ROOT / "data" / "items"
READING_SETS = ("multihop", "multilingual", "typo", "association", "poetry")
LAST_NEWLINE_SETS = ("poetry",)
TARGET_GRADED_SETS = ("multihop", "multilingual")
INTERMEDIATE_GRADED_SETS = ("poetry",)


@dataclass(frozen=True)
class Item:
    set_name: str
    name: str
    prompt: str
    target: str | None
    intermediates: tuple[str, ...]

    @property
    def key(self) -> tuple[str, str]:
        return (self.set_name, self.name)

    def correctness_target(self) -> str | None:
        """The answer the greedy next token is graded against, or ``None``."""
        if self.set_name in TARGET_GRADED_SETS:
            return self.target
        if self.set_name in INTERMEDIATE_GRADED_SETS:
            return self.intermediates[0]
        return None


def load_items(set_names: Sequence[str], items_dir: Path = ITEMS_DIR) -> list[Item]:
    items = []
    for set_name in set_names:
        raw = json.loads((items_dir / f"lens-eval-{set_name}.json").read_text())["items"]
        for entry in raw:
            items.append(Item(set_name=set_name, name=entry["name"], prompt=entry["prompt"],
                              target=entry.get("target"), intermediates=tuple(entry["intermediates"])))
    keys = [item.key for item in items]
    if len(set(keys)) != len(keys):
        raise ValueError("item keys are not unique")
    return items


def load_two_hop(items_dir: Path = ITEMS_DIR) -> list[dict]:
    return json.loads((items_dir / "probe-swap.json").read_text())["items"]


def surface_forms(word: str) -> list[str]:
    cased = sorted({word, word.capitalize(), word.lower()})
    return [prefix + form for form in cased for prefix in ("", " ")]


def candidate_ids(tokenizer, word: str) -> list[int]:
    """Ids of the single-token surface forms of ``word``, sorted; empty if none."""
    ids = set()
    for surface in surface_forms(word):
        encoded = tokenizer(surface, add_special_tokens=False).input_ids
        if len(encoded) == 1:
            ids.add(int(encoded[0]))
    return sorted(ids)


def readout_position(input_ids, tokenizer, set_name: str) -> int:
    """The readout position of an item's prompt, ``input_ids [1, S]``."""
    seq_len = input_ids.shape[1]
    if set_name not in LAST_NEWLINE_SETS:
        return seq_len - 1
    newlines = [p for p in range(seq_len) if "\n" in tokenizer.decode([int(input_ids[0, p])])]
    if not newlines:
        raise ValueError("no newline token in a last-newline prompt")
    return newlines[-1]


def next_token_matches(decoded_next_token: str, expected: str) -> bool:
    stripped = decoded_next_token.lstrip()
    return bool(stripped) and expected.strip().startswith(stripped)


def scoreable(items: Sequence[Item], tokenizer) -> tuple[list[Item], dict[tuple[str, str], dict[str, list[int]]], list]:
    """Items with at least one scoreable intermediate, their candidate ids, and the drops."""
    kept, candidates, dropped = [], {}, []
    for item in items:
        by_intermediate = {}
        for intermediate in item.intermediates:
            ids = candidate_ids(tokenizer, intermediate)
            if ids:
                by_intermediate[intermediate] = ids
            else:
                dropped.append([item.set_name, item.name, intermediate])
        if by_intermediate:
            kept.append(item)
            candidates[item.key] = by_intermediate
        else:
            dropped.append([item.set_name, item.name, None])
    for entry in dropped:
        logger.warning("dropped %s", entry)
    return kept, candidates, dropped


def non_semantic_ids(tokenizer, vocab_size: int, spared: set[int]) -> list[int]:
    """Readout Filtering: ids in ``range(vocab_size)`` whose decode has no letter or digit,
    minus ``spared``."""
    decoded = tokenizer.batch_decode([[i] for i in range(vocab_size)])
    return sorted(i for i, text in enumerate(decoded)
                  if not any(ch.isalnum() for ch in text) and i not in spared)


def split_dev_test(items: Sequence[Item], *, seed: int, dev_fraction: float,
                   never_dev: set[tuple[str, str]]) -> tuple[list[Item], list[Item]]:
    """``(dev, test)``, each in input order (rule in the module docstring)."""
    if not 0.0 < dev_fraction < 1.0:
        raise ValueError(f"dev_fraction {dev_fraction} out of (0, 1)")
    by_set: dict[str, list[Item]] = {}
    for item in items:
        by_set.setdefault(item.set_name, []).append(item)
    rng = np.random.default_rng(seed)
    dev_keys = set()
    for set_name in sorted(by_set):
        members = by_set[set_name]
        n_dev = max(1, int(dev_fraction * len(members)))
        eligible = [item for item in members if item.key not in never_dev]
        if len(eligible) < n_dev:
            raise ValueError(f"{set_name}: {len(eligible)} items may go to dev, need {n_dev}")
        order = rng.permutation(len(eligible)).tolist()
        dev_keys |= {eligible[i].key for i in order[:n_dev]}
    dev = [item for item in items if item.key in dev_keys]
    test = [item for item in items if item.key not in dev_keys]
    return dev, test
