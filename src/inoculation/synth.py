"""Generate the synthetic data for the social-bias extension through OpenRouter.

NOT BUILT YET, and the extension is not designed (config/design.yaml,
extensions.social_bias). Decided so far: the data is written by a model called
through OpenRouter. Intended: generation stops at
extensions.social_bias.max_usd, and the output goes to data/synthetic as JSONL
that data.read_split can load, so training and evaluation are shared with the
replication.
"""

from __future__ import annotations


def run(cfg: dict, root, **kwargs) -> dict:
    raise NotImplementedError("synthetic data generation is not built yet; the extension is not designed")
