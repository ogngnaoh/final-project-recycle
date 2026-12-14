"""Public, safe errors exposed by the image classifier."""


class InvalidImageError(ValueError):
    """The upload cannot be decoded as an intact image."""


class ImageTooLargeError(ValueError):
    """The upload exceeds byte or pixel limits."""


class UnsupportedImageError(ValueError):
    """The decoded format or animation is not supported."""


class ModelUnavailableError(RuntimeError):
    """Model loading or inference failed; retry after fixing the service."""
