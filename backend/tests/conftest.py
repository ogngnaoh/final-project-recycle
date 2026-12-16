"""Explicit inference doubles for tests of the original classifier stage."""

from unittest.mock import Mock

import pytest


@pytest.fixture
def baseline_refiner():
    """Keep original-stage tests independent of installed cross-check weights."""
    refiner = Mock()
    refiner.refine.side_effect = lambda _image_bytes, result: result
    return refiner
