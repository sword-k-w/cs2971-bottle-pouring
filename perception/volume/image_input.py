"""Decode cylinder photos consistently for calibration and reading."""

from io import BytesIO

_HEIC_BRANDS = {b"heic", b"heix", b"hevc", b"hevx"}


def is_heic(data: bytes) -> bool:
    if data[4:8] != b"ftyp":
        return False
    box_end = min(int.from_bytes(data[:4], "big"), len(data))
    return data[8:12] in _HEIC_BRANDS or any(
        data[i:i + 4] in _HEIC_BRANDS for i in range(16, box_end, 4)
    )


def open_heic(data: bytes):
    from PIL import Image, ImageOps
    from pillow_heif import register_heif_opener

    register_heif_opener()
    with Image.open(BytesIO(data), formats=["HEIF"]) as image:
        return ImageOps.exif_transpose(image).convert("RGB")


def decode_photo(data: bytes):
    import cv2
    import numpy as np

    if is_heic(data):
        try:
            image = open_heic(data)
        except (OSError, ValueError, EOFError):
            return None
        return cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR)
    # Preserve the pixel grid used by existing JPEG/PNG calibrations.
    flags = cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION
    return cv2.imdecode(np.frombuffer(data, np.uint8), flags) if data else None


def convert_heic_for_upload(data: bytes) -> bytes:
    if not is_heic(data):
        return data
    try:
        image = open_heic(data)
    except (OSError, ValueError, EOFError) as exc:
        raise ValueError("Cannot decode the HEIC photograph.") from exc
    output = BytesIO()
    image.save(output, format="JPEG", quality=95, subsampling=0)
    return output.getvalue()
