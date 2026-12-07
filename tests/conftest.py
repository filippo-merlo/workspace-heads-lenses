"""The test suite runs on CPU only, single-threaded, on a tiny random Qwen3.5."""

from __future__ import annotations

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import pytest  # noqa: E402
import torch  # noqa: E402


@pytest.fixture(scope="session", autouse=True)
def _single_thread():
    torch.set_num_threads(1)
