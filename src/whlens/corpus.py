"""The WikiText-103 records the lenses are fitted on.

Ayonrinde and Lindsey (2026, Appendix I) fit on 64 WikiText-103 sequences of 128 tokens.
Their released loader takes the first training records with at least 600 characters
after stripping, in file order, and uses each record's text as it is. We do the same.

The records are read straight from the cached parquet file of the first training shard.
"""

from __future__ import annotations

import logging

logger = logging.getLogger(__name__)


def load_records(fit_config: dict, n_records: int) -> list[str]:
    """The first ``n_records`` training records with ``>= min_chars`` stripped characters."""
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    path = hf_hub_download(
        fit_config["dataset"], fit_config["dataset_file"], repo_type="dataset"
    )
    records: list[str] = []
    for batch in pq.ParquetFile(path).iter_batches(batch_size=4096, columns=["text"]):
        for text in batch.column("text").to_pylist():
            if len(text.strip()) >= fit_config["min_chars"]:
                records.append(text)
                if len(records) == n_records:
                    logger.info("loaded %d records from %s", n_records, path)
                    return records
    raise RuntimeError(f"{path} holds only {len(records)} usable records, need {n_records}")
