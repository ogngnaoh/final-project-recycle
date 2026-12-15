"""Unit tests stay independent of any model weights installed on this machine."""

import pytest


@pytest.fixture(autouse=True)
def disable_optional_item_model(monkeypatch):
    """Test refinements by explicit injection, not a developer's optional weights."""
    monkeypatch.setenv("ML_ITEM_REFINEMENT", "off")
