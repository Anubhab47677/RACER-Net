from io import BytesIO
from PIL import Image, UnidentifiedImageError
from ..core.config import MAX_IMAGE_BYTES, MAX_IMAGE_PIXELS

class InvalidImage(ValueError):
    pass


def decode_image(data: bytes):
    if not data or len(data) > MAX_IMAGE_BYTES:
        raise InvalidImage("Image must be nonempty and at most 10 MiB")
    try:
        with Image.open(BytesIO(data)) as image:
            if image.format not in {"JPEG", "PNG", "WEBP"}:
                raise InvalidImage("Only JPEG, PNG and WebP images are supported")
            if image.width * image.height > MAX_IMAGE_PIXELS:
                raise InvalidImage("Image exceeds 20 megapixels")
            if getattr(image, "n_frames", 1) != 1:
                raise InvalidImage("Animated images are not supported")
            image.load()
            # Match Phase 7.4 RGB preprocessing; no extra resizing or rotation here.
            return image.convert("RGB")
    except (UnidentifiedImageError, OSError, SyntaxError, Image.DecompressionBombError) as exc:
        raise InvalidImage("Invalid or unreadable image") from exc
