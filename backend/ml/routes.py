"""HTTP adapter for image classification without recommendation or database logic."""

from threading import Lock

from flask import Blueprint, jsonify, request
from werkzeug.exceptions import RequestEntityTooLarge

from .classifier import ImageClassifier
from .errors import (
    ImageTooLargeError,
    InvalidImageError,
    ModelUnavailableError,
    UnsupportedImageError,
)
from .preprocessing import MAX_IMAGE_BYTES

MAX_REQUEST_BYTES = MAX_IMAGE_BYTES + 1024 * 1024


def _error_response(code, message, status):
    """Return a predictable error without exposing internal exception details."""
    return jsonify({"error": {"code": code, "message": message}}), status


def create_classification_blueprint(classifier=None, scan_handler=None):
    """Create routes using an injected classifier or one lazy, shared instance."""
    blueprint = Blueprint("classification", __name__)
    classifier_lock = Lock()

    def get_classifier():
        """Initialize the default classifier at most once for this blueprint."""
        nonlocal classifier
        with classifier_lock:
            if classifier is None:
                classifier = ImageClassifier()
        return classifier

    @blueprint.post("/classify")
    def classify_image():
        return classify_upload(jsonify)

    if scan_handler is not None:

        @blueprint.post("/scan")
        def scan_image():
            return classify_upload(scan_handler)

    def classify_upload(handle_result):
        """Classify one bounded multipart upload and preserve uncertain results."""
        # Include limited room for multipart headers, while bounding the image
        # itself independently before passing its bytes to the classifier.
        request.max_content_length = MAX_REQUEST_BYTES
        try:
            uploaded_image = request.files.get("image")
            if uploaded_image is None or not uploaded_image.filename:
                return _error_response(
                    "missing_image", "An image file with a filename is required.", 400
                )

            image_bytes = uploaded_image.read(MAX_IMAGE_BYTES + 1)
            if len(image_bytes) > MAX_IMAGE_BYTES:
                raise ImageTooLargeError("Image exceeds the upload byte limit.")

            result = get_classifier().classify(image_bytes)
        except (ImageTooLargeError, RequestEntityTooLarge):
            return _error_response(
                "image_too_large", "The uploaded image is too large.", 413
            )
        except UnsupportedImageError:
            return _error_response(
                "unsupported_image", "The uploaded image format is not supported.", 415
            )
        except InvalidImageError:
            return _error_response(
                "invalid_image", "The uploaded file is not a valid image.", 400
            )
        except ModelUnavailableError:
            return _error_response(
                "model_unavailable",
                "Image classification is temporarily unavailable. Please try again later.",
                503,
            )

        return handle_result(result)

    return blueprint
