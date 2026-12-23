import json

import pytest

from src.data import ROOT
from src.train import run


def flatten(tree, prefix=""):
    if isinstance(tree, dict):
        for key, value in tree.items():
            yield from flatten(value, f"{prefix}/{key}")
    elif isinstance(tree, list):
        for i, value in enumerate(tree):
            yield from flatten(value, f"{prefix}/{i}")
    else:
        yield prefix, tree


def test_training_reproduces_the_committed_metrics():
    """Retrains everything, so it takes a minute or two."""
    saved = dict(flatten(json.loads((ROOT / "reports" / "metrics.json").read_text())))
    fresh = dict(flatten(run()["metrics"]))
    assert fresh.keys() == saved.keys()
    for key, value in saved.items():
        # A small tolerance absorbs floating-point differences between machines.
        expected = value if isinstance(value, str) else pytest.approx(value, rel=1e-3)
        assert fresh[key] == expected, key
