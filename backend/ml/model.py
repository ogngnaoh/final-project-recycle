"""Load verified local ONNX weights once, with no network during requests."""

import hashlib
import os
from pathlib import Path
from threading import Lock

import numpy as np

from .catalog import DEFAULT_MODEL_PATH, MODEL_BYTES, MODEL_SHA256
from .errors import ModelUnavailableError


def verify_model(path: Path) -> None:
    """Reject missing, substituted, or incomplete weights before inference."""
    try:
        if path.stat().st_size != MODEL_BYTES:
            raise ModelUnavailableError("Model verification failed.")
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if digest != MODEL_SHA256:
            raise ModelUnavailableError("Model verification failed.")
    except OSError as exc:
        raise ModelUnavailableError(
            "Download the model before classifying images."
        ) from exc


class OnnxPredictor:  # pylint: disable=too-few-public-methods
    """Lazily reuse a CPU inference session, including concurrent first use."""

    def __init__(self, model_path=None):
        self.model_path = Path(
            model_path or os.getenv("ML_MODEL_PATH") or DEFAULT_MODEL_PATH
        )
        self._session = None
        self._input_name = None
        self._lock = Lock()

    def _load(self):
        with self._lock:
            if self._session is None:
                verify_model(self.model_path)
                try:
                    # Unit tests and health checks do not need the runtime/model.
                    import onnxruntime as ort  # pylint: disable=import-outside-toplevel

                    options = ort.SessionOptions()
                    options.intra_op_num_threads = 1
                    session = ort.InferenceSession(
                        str(self.model_path),
                        sess_options=options,
                        providers=["CPUExecutionProvider"],
                    )
                    inputs = session.get_inputs()
                    if (
                        len(inputs) != 1
                        or inputs[0].type != "tensor(float)"
                        or inputs[0].shape[1:] != [224, 224, 3]
                    ):
                        raise ModelUnavailableError("Unexpected model input signature.")
                    self._input_name = inputs[0].name
                    self._session = session
                except ModelUnavailableError:
                    raise
                except Exception as exc:  # pylint: disable=broad-exception-caught
                    raise ModelUnavailableError(
                        "Unable to load classification model."
                    ) from exc
        return self._session

    def predict(self, tensor: np.ndarray) -> np.ndarray:
        """Return model probabilities without applying softmax a second time."""
        session = self._load()
        try:
            return session.run(None, {self._input_name: tensor})[0]
        except Exception as exc:  # pylint: disable=broad-exception-caught
            raise ModelUnavailableError("Image classification failed.") from exc
