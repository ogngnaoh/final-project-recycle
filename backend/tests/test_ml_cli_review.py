"""The ordinary classification CLI requires the complete inference pipeline."""

import json
import sys
from unittest.mock import Mock

import numpy as np
from PIL import Image
import pytest

from ml import __main__ as classify_cli
from ml.errors import ModelUnavailableError
from ml.item_catalog import ITEM_TYPES


def similarities(item_type, score):
    values = np.full(len(ITEM_TYPES), 0.03)
    values[
        next(index for index, item in enumerate(ITEM_TYPES) if item.key == item_type)
    ] = score
    return values


@pytest.fixture
def cli_models(tmp_path, monkeypatch):
    """Use the real CLI and classifier with deterministic inference models."""
    source = tmp_path / "item.png"
    Image.new("RGB", (16, 16), "green").save(source)
    monkeypatch.setattr(sys, "argv", ["ml", str(source)])
    broad = Mock()
    broad.predict.return_value = [[0.9, 0.1, 0, 0, 0, 0, 0]]
    model = Mock()
    model.predict.return_value = similarities("plastic_bottle", 0.2)
    model.predict_context.return_value = similarities("glass_bottle", 0.2)
    monkeypatch.setattr("ml.classifier.OnnxPredictor", Mock(return_value=broad))
    monkeypatch.setattr("ml.adjudication.SiglipPredictor", Mock(return_value=model))
    return broad, model


@pytest.mark.parametrize("obsolete_setting", [None, "off"])
def test_plain_cli_always_runs_cross_check(
    cli_models, monkeypatch, capsys, obsolete_setting
):
    broad, model = cli_models
    for name in ("ML_ITEM_REFINEMENT", "ML_GLASS_CONTEXT"):
        if obsolete_setting is None:
            monkeypatch.delenv(name, raising=False)
        else:
            monkeypatch.setenv(name, obsolete_setting)

    classify_cli.main()

    captured = capsys.readouterr()
    result = json.loads(captured.out)
    assert captured.err == ""
    assert result["category"] == "plastic_bottle"
    assert result["baseline"]["category"] == "metal"
    assert result["decision"]["reason"] == "category_corrected"
    broad.predict.assert_called_once()
    assert model.predict.call_count == 2


@pytest.mark.parametrize("decision_status", ["uncertain", "fallback"])
def test_completed_uncertain_and_weak_evidence_remain_successful(
    cli_models, capsys, decision_status
):
    _, model = cli_models
    if decision_status == "uncertain":
        model.predict.side_effect = [
            similarities("glass_bottle", 0.2),
            similarities("paper_sheet", 0.2),
        ]
    else:
        model.predict.return_value = similarities("beverage_can", 0.11)

    classify_cli.main()

    captured = capsys.readouterr()
    result = json.loads(captured.out)
    assert captured.err == ""
    assert result["decision"]["status"] == decision_status
    assert len(result["decision"]["views"]) == 2


def test_plain_cli_runs_required_glass_context(cli_models, capsys):
    _, model = cli_models
    model.predict.return_value = similarities("glass_bottle", 0.11)

    classify_cli.main()

    result = json.loads(capsys.readouterr().out)
    assert result["category"] == "glass"
    assert result["decision"]["reason"] == "contextual_glass_recovered"
    assert model.predict_context.call_count == 2


@pytest.mark.parametrize("failure_stage", ["cross_check", "context"])
def test_plain_cli_fails_when_required_inference_fails(
    cli_models, capsys, failure_stage
):
    _, model = cli_models
    private_failure = ModelUnavailableError("/private/model/path: failure details")
    if failure_stage == "cross_check":
        model.predict.side_effect = private_failure
    else:
        model.predict.return_value = similarities("glass_bottle", 0.11)
        model.predict_context.side_effect = private_failure

    with pytest.raises(SystemExit) as error:
        classify_cli.main()

    captured = capsys.readouterr()
    assert error.value.code == 1
    assert captured.out == ""
    assert "Classification error:" in captured.err
    assert "unavailable" in captured.err
    assert "private/model/path" not in captured.err
