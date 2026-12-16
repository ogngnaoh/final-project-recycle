"""Offline model lifecycle tests with tiny verified files and a fake runtime."""

from concurrent.futures import ThreadPoolExecutor
import hashlib
from io import BytesIO
import json
from pathlib import Path
import sys
from threading import Barrier
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from ml import download_model as download
from ml import model
from ml import __main__ as classify_cli
from ml.errors import InvalidImageError, ModelUnavailableError


@pytest.fixture
def weights(tmp_path, monkeypatch):
    """Use known bytes to exercise real size/hash checks without model downloads."""
    contents = b"a small stand-in for the pinned ONNX artifact"
    monkeypatch.setattr(model, "MODEL_BYTES", len(contents))
    monkeypatch.setattr(download, "MODEL_BYTES", len(contents))
    monkeypatch.setattr(model, "MODEL_SHA256", hashlib.sha256(contents).hexdigest())
    path = tmp_path / "weights.onnx"
    path.write_bytes(contents)
    return path


@pytest.fixture
def runtime(monkeypatch):
    session = Mock()
    session.get_inputs.return_value = [
        SimpleNamespace(name="pixels", type="tensor(float)", shape=[1, 224, 224, 3])
    ]
    session.run.return_value = [np.array([[1, 0, 0, 0, 0, 0, 0]], dtype=np.float32)]
    options = SimpleNamespace()
    module = SimpleNamespace(
        SessionOptions=Mock(return_value=options),
        InferenceSession=Mock(return_value=session),
    )
    monkeypatch.setitem(sys.modules, "onnxruntime", module)
    return module, session, options


def test_verified_weights_pass(weights):
    model.verify_model(weights)


def test_missing_weights_raise_actionable_error(tmp_path):
    with pytest.raises(ModelUnavailableError, match="Download the model"):
        model.verify_model(tmp_path / "missing.onnx")


def test_wrong_size_is_rejected(weights):
    weights.write_bytes(b"partial")
    with pytest.raises(ModelUnavailableError, match="verification failed"):
        model.verify_model(weights)


def test_same_size_substitution_is_rejected(weights):
    weights.write_bytes(b"x" * weights.stat().st_size)
    with pytest.raises(ModelUnavailableError, match="verification failed"):
        model.verify_model(weights)


def test_unreadable_weights_wrap_os_error(weights, monkeypatch):
    monkeypatch.setattr(Path, "open", Mock(side_effect=PermissionError("private path")))
    with pytest.raises(ModelUnavailableError, match="Download the model") as error:
        model.verify_model(weights)
    assert isinstance(error.value.__cause__, PermissionError)


def test_predictor_path_configuration(monkeypatch, tmp_path):
    env_path = tmp_path / "environment.onnx"
    explicit = tmp_path / "explicit.onnx"
    monkeypatch.setenv("ML_MODEL_PATH", str(env_path))
    assert model.OnnxPredictor().model_path == env_path
    assert model.OnnxPredictor(explicit).model_path == explicit
    monkeypatch.delenv("ML_MODEL_PATH")
    assert model.OnnxPredictor().model_path == model.DEFAULT_MODEL_PATH


def test_session_is_lazy_cached_and_cpu_only(weights, runtime):
    module, session, options = runtime
    predictor = model.OnnxPredictor(weights)
    module.InferenceSession.assert_not_called()
    tensor = np.zeros((1, 224, 224, 3), dtype=np.float32)

    first = predictor.predict(tensor)
    second = predictor.predict(tensor)

    assert first is session.run.return_value[0]
    assert second is first
    module.InferenceSession.assert_called_once_with(
        str(weights), sess_options=options, providers=["CPUExecutionProvider"]
    )
    assert options.intra_op_num_threads == 1
    assert session.run.call_count == 2
    args = session.run.call_args.args
    assert args[0] is None
    assert args[1]["pixels"] is tensor


def test_concurrent_first_requests_construct_only_one_session(weights, runtime):
    module, session, _ = runtime
    predictor = model.OnnxPredictor(weights)
    start = Barrier(8)
    tensor = np.zeros((1, 224, 224, 3), dtype=np.float32)

    def predict(_):
        start.wait(timeout=5)
        return predictor.predict(tensor)

    with ThreadPoolExecutor(max_workers=8) as executor:
        results = list(executor.map(predict, range(8)))

    module.InferenceSession.assert_called_once()
    assert session.run.call_count == 8
    assert all(result is results[0] for result in results)


def test_missing_model_never_constructs_session(tmp_path, runtime):
    module, _, _ = runtime
    with pytest.raises(ModelUnavailableError):
        model.OnnxPredictor(tmp_path / "missing").predict(np.zeros(1))
    module.InferenceSession.assert_not_called()


def test_missing_runtime_is_reported_as_model_unavailable(weights, monkeypatch):
    monkeypatch.setitem(sys.modules, "onnxruntime", None)
    with pytest.raises(ModelUnavailableError, match="Unable to load"):
        model.OnnxPredictor(weights).predict(np.zeros(1))


@pytest.mark.parametrize(
    "inputs",
    [
        [],
        [SimpleNamespace(name="x", type="tensor(double)", shape=[1, 224, 224, 3])],
        [SimpleNamespace(name="x", type="tensor(float)", shape=[1, 3, 224, 224])],
        [SimpleNamespace(name="x", type="tensor(float)", shape=[1, 224, 224, 1])],
        [SimpleNamespace(name="x"), SimpleNamespace(name="y")],
    ],
)
def test_unexpected_model_signature_is_rejected(weights, runtime, inputs):
    _, session, _ = runtime
    session.get_inputs.return_value = inputs
    with pytest.raises(ModelUnavailableError, match="input signature"):
        model.OnnxPredictor(weights).predict(np.zeros(1))
    session.run.assert_not_called()


def test_session_load_failure_can_be_retried(weights, runtime):
    module, session, _ = runtime
    module.InferenceSession.side_effect = [RuntimeError("bad session"), session]
    predictor = model.OnnxPredictor(weights)
    with pytest.raises(ModelUnavailableError, match="Unable to load"):
        predictor.predict(np.zeros(1))
    assert predictor.predict(np.zeros(1)) is session.run.return_value[0]
    assert module.InferenceSession.call_count == 2


def test_inference_errors_are_wrapped(weights, runtime):
    _, session, _ = runtime
    session.run.side_effect = RuntimeError("internal runtime details")
    with pytest.raises(ModelUnavailableError, match="classification failed") as error:
        model.OnnxPredictor(weights).predict(np.zeros(1))
    assert "internal runtime details" not in str(error.value)
    assert isinstance(error.value.__cause__, RuntimeError)


def test_existing_valid_model_does_not_access_network(weights, monkeypatch):
    opener = Mock(side_effect=AssertionError("Network must not be used"))
    monkeypatch.setattr(download, "urlopen", opener)
    assert download.download_model(weights) == weights
    opener.assert_not_called()


def test_existing_corrupt_model_is_preserved(weights, monkeypatch):
    weights.write_bytes(b"corrupt local file")
    opener = Mock()
    monkeypatch.setattr(download, "urlopen", opener)
    with pytest.raises(ModelUnavailableError):
        download.download_model(weights)
    assert weights.read_bytes() == b"corrupt local file"
    opener.assert_not_called()


def test_download_verifies_before_atomic_install(weights, tmp_path, monkeypatch):
    contents = weights.read_bytes()
    destination = tmp_path / "nested" / "installed.onnx"
    opener = Mock(return_value=BytesIO(contents))
    monkeypatch.setattr(download, "urlopen", opener)
    original_verify = model.verify_model
    verified = []

    def verify_temporary(path):
        assert path.suffix == ".part"
        assert path.parent == destination.parent
        assert not destination.exists()
        original_verify(path)
        verified.append(path)

    monkeypatch.setattr(download, "verify_model", verify_temporary)

    assert download.download_model(destination) == destination

    assert destination.read_bytes() == contents
    assert len(verified) == 1 and not verified[0].exists()
    assert list(destination.parent.iterdir()) == [destination]
    opener.assert_called_once_with(download.MODEL_URL, timeout=60)


@pytest.mark.parametrize("failure", ["too_long", "too_short", "wrong_hash", "network"])
def test_failed_download_removes_partial_file(weights, tmp_path, monkeypatch, failure):
    contents = weights.read_bytes()
    destination = tmp_path / "install" / "model.onnx"
    if failure == "network":
        opener = Mock(side_effect=OSError("connection lost"))
        exception = OSError
    else:
        payload = {
            "too_long": contents + b"extra",
            "too_short": contents[:-1],
            "wrong_hash": b"x" * len(contents),
        }[failure]
        opener = Mock(return_value=BytesIO(payload))
        exception = ValueError if failure == "too_long" else ModelUnavailableError
    monkeypatch.setattr(download, "urlopen", opener)

    with pytest.raises(exception):
        download.download_model(destination)

    assert not destination.exists()
    assert list(destination.parent.iterdir()) == []


def test_download_cli_accepts_explicit_output(tmp_path, monkeypatch, capsys):
    destination = tmp_path / "model.onnx"
    cross_check = tmp_path / "cross-check.onnx"
    installer = Mock(return_value=destination)
    cross_check_installer = Mock(return_value=cross_check)
    monkeypatch.setattr(download, "download_model", installer)
    monkeypatch.setattr(download, "download_item_model", cross_check_installer)
    monkeypatch.setenv("ML_ITEM_MODEL_PATH", str(cross_check))
    monkeypatch.setattr(sys, "argv", ["download_model", "--output", str(destination)])

    download.main()

    installer.assert_called_once_with(destination)
    cross_check_installer.assert_called_once_with(cross_check)
    output = capsys.readouterr().out
    assert str(destination) in output
    assert str(cross_check) in output


def test_download_cli_verifies_both_default_models(monkeypatch):
    baseline = Mock(return_value=download.DEFAULT_MODEL_PATH)
    cross_check = Mock(return_value=download.DEFAULT_ITEM_MODEL_PATH)
    monkeypatch.setattr(download, "download_model", baseline)
    monkeypatch.setattr(download, "download_item_model", cross_check)
    monkeypatch.delenv("ML_MODEL_PATH", raising=False)
    monkeypatch.delenv("ML_ITEM_MODEL_PATH", raising=False)
    monkeypatch.setattr(sys, "argv", ["download_model"])

    download.main()

    baseline.assert_called_once_with(download.DEFAULT_MODEL_PATH)
    cross_check.assert_called_once_with(download.DEFAULT_ITEM_MODEL_PATH)


def test_download_cli_does_not_report_success_for_partial_install(monkeypatch, capsys):
    monkeypatch.setattr(
        download, "download_model", Mock(return_value=Path("base.onnx"))
    )
    monkeypatch.setattr(
        download,
        "download_item_model",
        Mock(side_effect=ModelUnavailableError("Cross-check model unavailable")),
    )
    monkeypatch.setattr(sys, "argv", ["download_model"])

    with pytest.raises(ModelUnavailableError, match="Cross-check model unavailable"):
        download.main()

    assert capsys.readouterr().out == ""


def test_classification_cli_bounds_read_and_prints_json(tmp_path, monkeypatch, capsys):
    source = tmp_path / "large-upload.png"
    source.write_bytes(b"0123456789")
    classifier = Mock()
    classifier.classify.return_value = {"status": "identified", "category": "metal"}
    monkeypatch.setattr(classify_cli, "ImageClassifier", Mock(return_value=classifier))
    monkeypatch.setattr(classify_cli, "MAX_IMAGE_BYTES", 3)
    monkeypatch.setattr(sys, "argv", ["ml", str(source)])

    classify_cli.main()

    classifier.classify.assert_called_once_with(b"0123")
    assert json.loads(capsys.readouterr().out) == classifier.classify.return_value


@pytest.mark.parametrize(
    "error", [InvalidImageError("invalid photo"), ModelUnavailableError("no model")]
)
def test_classification_cli_reports_failures(tmp_path, monkeypatch, capsys, error):
    source = tmp_path / "item.png"
    source.write_bytes(b"image bytes")
    classifier = Mock()
    classifier.classify.side_effect = error
    monkeypatch.setattr(classify_cli, "ImageClassifier", Mock(return_value=classifier))
    monkeypatch.setattr(sys, "argv", ["ml", str(source)])

    with pytest.raises(SystemExit) as exit_info:
        classify_cli.main()

    assert exit_info.value.code == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "Classification error:" in captured.err
    assert str(error) in captured.err


def test_classification_cli_reports_missing_file(tmp_path, monkeypatch, capsys):
    constructor = Mock()
    monkeypatch.setattr(classify_cli, "ImageClassifier", constructor)
    monkeypatch.setattr(sys, "argv", ["ml", str(tmp_path / "missing.png")])
    with pytest.raises(SystemExit) as exit_info:
        classify_cli.main()
    assert exit_info.value.code == 1
    assert "Classification error:" in capsys.readouterr().err
    constructor.assert_not_called()
