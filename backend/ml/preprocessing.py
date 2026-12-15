"""Validate uploads and create the pinned MobileNetV2 input tensor."""

from io import BytesIO
import warnings

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

from .errors import InvalidImageError, ImageTooLargeError, UnsupportedImageError

MAX_IMAGE_BYTES = 8 * 1024 * 1024
MAX_IMAGE_PIXELS = 20_000_000
IMAGE_SIZE = 224
SUPPORTED_FORMATS = {"JPEG", "PNG", "WEBP"}


def decode_image(image_bytes: bytes) -> Image.Image:
    """Validate and decode an oriented RGB image, without model-specific resizing."""
    if not isinstance(image_bytes, bytes) or not image_bytes:
        raise InvalidImageError("Provide a non-empty image file.")
    if len(image_bytes) > MAX_IMAGE_BYTES:
        raise ImageTooLargeError("Image must be at most 8 MiB.")

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(BytesIO(image_bytes)) as image:
                if image.width * image.height > MAX_IMAGE_PIXELS:
                    raise ImageTooLargeError("Image must be at most 20 megapixels.")
                if image.format not in SUPPORTED_FORMATS:
                    raise UnsupportedImageError("Use a JPEG, PNG, or WebP image.")
                if getattr(image, "n_frames", 1) != 1:
                    raise UnsupportedImageError("Animated images are not supported.")
                image.verify()

            # verify() invalidates the decoder. Reopen and actually decode pixels
            # to reject truncated JPEGs that header inspection alone can miss.
            with Image.open(BytesIO(image_bytes)) as image:
                image.load()
                oriented = ImageOps.exif_transpose(image)
                rgba = oriented.convert("RGBA")
                background = Image.new("RGBA", rgba.size, "white")
                rgb = Image.alpha_composite(background, rgba).convert("RGB")
                return rgb
    except (Image.DecompressionBombError, Image.DecompressionBombWarning) as exc:
        raise ImageTooLargeError("Image dimensions exceed the safety limit.") from exc
    except (ImageTooLargeError, UnsupportedImageError):
        raise
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError) as exc:
        raise InvalidImageError("Image is invalid or incomplete.") from exc


def preprocess_image(image_bytes: bytes) -> np.ndarray:
    """Keep the original MobileNet center crop and float32 NHWC normalization."""
    rgb = decode_image(image_bytes)
    square = ImageOps.fit(
        rgb, (IMAGE_SIZE, IMAGE_SIZE), method=Image.Resampling.BILINEAR
    )
    pixels = np.asarray(square, dtype=np.float32)
    return np.ascontiguousarray((pixels / np.float32(127.5) - 1.0)[None])
