"""Offline SigLIP 2 image embeddings using the existing ONNX CPU runtime."""

import hashlib
import os
from pathlib import Path
from threading import Lock

import numpy as np
from PIL import Image

from .errors import ModelUnavailableError
from .item_catalog import (
    CONTAINER_BANK_ID,
    CONTAINER_ITEM_DESCRIPTIONS,
    CONTAINER_TEXT_EMBEDDINGS_PATH,
    CONTAINER_TEXT_EMBEDDINGS_SHA256,
    CONTEXT_BANK_ID,
    CONTEXT_PROMPT_TEMPLATES,
    CONTEXT_TEXT_EMBEDDINGS_PATH,
    CONTEXT_TEXT_EMBEDDINGS_SHA256,
    DEFAULT_ITEM_MODEL_PATH,
    ITEM_MODEL_BYTES,
    ITEM_MODEL_REVISION,
    ITEM_MODEL_SHA256,
    ITEM_TYPES,
    ORGANIC_BANK_ID,
    ORGANIC_ITEM_DESCRIPTIONS,
    ORGANIC_TEXT_EMBEDDINGS_PATH,
    ORGANIC_TEXT_EMBEDDINGS_SHA256,
    PROMPT_TEMPLATES,
    TEXT_EMBEDDINGS_PATH,
    TEXT_EMBEDDINGS_SHA256,
    TEXT_MODEL_SHA256,
)


def verify_item_model(path: Path) -> None:
    """Require the exact pinned FP16 image encoder, never arbitrary weights."""
    try:
        if path.stat().st_size != ITEM_MODEL_BYTES:
            raise ModelUnavailableError("Item model verification failed.")
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if digest != ITEM_MODEL_SHA256:
            raise ModelUnavailableError("Item model verification failed.")
    except OSError as exc:
        raise ModelUnavailableError("Install the optional item model first.") from exc


def preprocess_item_image(image: Image.Image) -> np.ndarray:
    """Use SigLIP's full-frame bilinear resize and NCHW [-1, 1] contract."""
    pixels = np.asarray(
        image.resize((224, 224), Image.Resampling.BILINEAR), dtype=np.float32
    )
    return np.ascontiguousarray(
        (pixels / np.float32(127.5) - 1).transpose(2, 0, 1)[None]
    )


def _read_embeddings(path, templates, *, bank_id=None, sha256=None, descriptions=None):
    """Validate a complete text bank before making any of its vectors available."""
    if sha256 is not None:
        with Path(path).open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != sha256:
                raise ValueError("Unverified text embeddings.")
    descriptions = (
        [item.description for item in ITEM_TYPES]
        if descriptions is None
        else list(descriptions)
    )
    with np.load(path, allow_pickle=False) as data:
        if (
            np.asarray(data["keys"]).tolist() != [item.key for item in ITEM_TYPES]
            or str(data["revision"]) != ITEM_MODEL_REVISION
            or np.asarray(data["descriptions"]).tolist() != descriptions
            or np.asarray(data["templates"]).tolist() != list(templates)
            or str(data["text_model_sha256"]) != TEXT_MODEL_SHA256
        ):
            raise ValueError("Stale item text metadata.")
        if bank_id is not None and str(data["bank_id"]) != bank_id:
            raise ValueError("Unexpected text bank identity.")
        if (
            bank_id in {CONTAINER_BANK_ID, ORGANIC_BANK_ID}
            and str(data["base_embeddings_sha256"]) != TEXT_EMBEDDINGS_SHA256
        ):
            raise ValueError("Unexpected primary text bank provenance.")
        embeddings = np.asarray(data["embeddings"], dtype=np.float32)
    if (
        embeddings.shape != (len(ITEM_TYPES), 768)
        or not np.all(np.isfinite(embeddings))
        or not np.allclose(np.linalg.norm(embeddings, axis=1), 1, atol=1e-4)
    ):
        raise ValueError("Unexpected item text embeddings.")
    return embeddings


def _profile_enabled(value, variable):
    """Resolve an explicit boolean before the opt-in environment default."""
    if value is not None and not isinstance(value, bool):
        raise ValueError("Prompt profile selection must be a boolean or None.")
    return os.getenv(variable, "off").lower() == "on" if value is None else value


# Separate bank paths and caches keep optional failures isolated.
class SiglipPredictor:  # pylint: disable=too-many-instance-attributes
    """Load one image session; text descriptions are encoded once at build time."""

    def __init__(  # pylint: disable=too-many-arguments
        self,
        model_path=None,
        embeddings_path=TEXT_EMBEDDINGS_PATH,
        *,
        context_embeddings_path=CONTEXT_TEXT_EMBEDDINGS_PATH,
        container_embeddings_path=CONTAINER_TEXT_EMBEDDINGS_PATH,
        use_container_prompts=None,
        organic_embeddings_path=ORGANIC_TEXT_EMBEDDINGS_PATH,
        use_organic_prompts=None,
    ):
        self.model_path = Path(
            model_path or os.getenv("ML_ITEM_MODEL_PATH") or DEFAULT_ITEM_MODEL_PATH
        )
        self.embeddings_path = Path(embeddings_path)
        self.context_embeddings_path = Path(context_embeddings_path)
        self.container_embeddings_path = Path(container_embeddings_path)
        self.organic_embeddings_path = Path(organic_embeddings_path)
        self._use_container_prompts = _profile_enabled(
            use_container_prompts, "ML_CONTAINER_PROMPTS"
        )
        self._use_organic_prompts = _profile_enabled(
            use_organic_prompts, "ML_ORGANIC_PROMPTS"
        )
        if self.use_container_prompts and self.use_organic_prompts:
            raise ValueError(
                "Container and organic prompt profiles cannot be combined."
            )
        self._session = None
        self._text_embeddings = None
        self._context_text_embeddings = None
        self._lock = Lock()

    @property
    def use_container_prompts(self):
        """Keep the chosen bank stable for this predictor's cached session."""
        return self._use_container_prompts

    @property
    def use_organic_prompts(self):
        """Keep this independent experimental profile fixed for the cached session."""
        return self._use_organic_prompts

    @property
    def text_bank(self):
        """Identify the selected bank, including an unavailable requested bank."""
        if not self.use_container_prompts and not self.use_organic_prompts:
            return None
        bank_id, sha256 = (
            (ORGANIC_BANK_ID, ORGANIC_TEXT_EMBEDDINGS_SHA256)
            if self.use_organic_prompts
            else (CONTAINER_BANK_ID, CONTAINER_TEXT_EMBEDDINGS_SHA256)
        )
        return {
            "id": bank_id,
            "templates": list(PROMPT_TEMPLATES),
            "sha256": sha256,
            "base_embeddings_sha256": TEXT_EMBEDDINGS_SHA256,
        }

    def _load_selected_embeddings(self):
        """Never silently substitute primary vectors for a requested new bank."""
        if self.use_organic_prompts:
            return _read_embeddings(
                self.organic_embeddings_path,
                PROMPT_TEMPLATES,
                bank_id=ORGANIC_BANK_ID,
                sha256=ORGANIC_TEXT_EMBEDDINGS_SHA256,
                descriptions=ORGANIC_ITEM_DESCRIPTIONS,
            )
        if self.use_container_prompts:
            return _read_embeddings(
                self.container_embeddings_path,
                PROMPT_TEMPLATES,
                bank_id=CONTAINER_BANK_ID,
                sha256=CONTAINER_TEXT_EMBEDDINGS_SHA256,
                descriptions=CONTAINER_ITEM_DESCRIPTIONS,
            )
        return _read_embeddings(self.embeddings_path, PROMPT_TEMPLATES)

    def _load(self):
        with self._lock:
            if self._session is not None:
                return self._session
            verify_item_model(self.model_path)
            try:
                import onnxruntime as ort  # pylint: disable=import-outside-toplevel

                embeddings = self._load_selected_embeddings()
                # Preserve the baseline's CPU/thread setup without coupling the
                # two loaders, which have different tensor and metadata checks.
                # pylint: disable=duplicate-code
                options = ort.SessionOptions()
                options.intra_op_num_threads = 1
                session = ort.InferenceSession(
                    str(self.model_path),
                    sess_options=options,
                    providers=["CPUExecutionProvider"],
                )
                inputs = session.get_inputs()
                # pylint: enable=duplicate-code
                outputs = session.get_outputs()
                if (
                    len(inputs) != 1
                    or inputs[0].name != "pixel_values"
                    or inputs[0].type != "tensor(float)"
                    or len(inputs[0].shape) != 4
                ):
                    raise ValueError("Unexpected item model input signature.")
                if (
                    inputs[0].shape[1] not in (3, "num_channels")
                    or inputs[0].shape[2] not in (224, "height")
                    or inputs[0].shape[3] not in (224, "width")
                    or not any(out.name == "pooler_output" for out in outputs)
                ):
                    raise ValueError("Unexpected item model signature.")
                self._text_embeddings = embeddings
                self._session = session
            except Exception as exc:  # pylint: disable=broad-exception-caught
                raise ModelUnavailableError(
                    "Unable to load item refinement model."
                ) from exc
        return self._session

    def _load_context(self):
        """Load the optional bank independently without replacing the primary bank."""
        self._load()
        with self._lock:
            if self._context_text_embeddings is None:
                try:
                    embeddings = _read_embeddings(
                        self.context_embeddings_path,
                        CONTEXT_PROMPT_TEMPLATES,
                        bank_id=CONTEXT_BANK_ID,
                        sha256=CONTEXT_TEXT_EMBEDDINGS_SHA256,
                    )
                except Exception as exc:  # pylint: disable=broad-exception-caught
                    raise ModelUnavailableError(
                        "Unable to load context text embeddings."
                    ) from exc
                self._context_text_embeddings = embeddings
        return self._context_text_embeddings

    def predict(self, image: Image.Image) -> np.ndarray:
        """Return cosine similarities, not softmax probabilities or accuracy."""
        session = self._load()
        return self._predict_scores(session, image, self._text_embeddings)

    def predict_context(self, image: Image.Image) -> np.ndarray:
        """Score the auxiliary bank with the same verified image encoder session."""
        embeddings = self._load_context()
        return self._predict_scores(self._session, image, embeddings)

    @staticmethod
    def _predict_scores(session, image, embeddings):
        try:
            output = np.asarray(
                session.run(
                    ["pooler_output"], {"pixel_values": preprocess_item_image(image)}
                )[0],
                dtype=np.float32,
            )
            norm = np.linalg.norm(output)
            if (
                output.shape != (1, 768)
                or not np.all(np.isfinite(output))
                or not np.isfinite(norm)
                or norm <= 0
            ):
                raise ValueError("Invalid image embedding.")
            return np.clip((output / norm @ embeddings.T)[0], -1, 1)
        except Exception as exc:  # pylint: disable=broad-exception-caught
            raise ModelUnavailableError("Item refinement inference failed.") from exc
