"""Remove what a photograph says about its owner: GPS position, time, camera.

Losslessly. The compressed pixels are copied as they are, so a stored image
gives exactly the prediction of the original and does not grow. Only the
orientation is written back, because both the browser and GeoCLIP need it.
"""
import io
import struct
import zlib

from PIL import Image, ImageOps

_ORIENTATION = 0x0112
_PNG = b"\x89PNG\r\n\x1a\n"
_PNG_METADATA = {b"eXIf", b"tEXt", b"zTXt", b"iTXt", b"tIME"}


def strip_metadata(data: bytes, max_pixels: int | None = None) -> bytes:
    """Raises ValueError when `data` is too large or Pillow cannot open it."""
    try:
        with Image.open(io.BytesIO(data)) as image:
            if max_pixels and image.width * image.height > max_pixels:
                raise ValueError(f"the image exceeds {max_pixels // 1_000_000} megapixels")
            orientation = image.getexif().get(_ORIENTATION, 1)
            exif = b""
            if orientation in range(2, 9):
                block = Image.Exif()
                block[_ORIENTATION] = orientation
                exif = block.tobytes().removeprefix(b"Exif\x00\x00")
            try:
                if data.startswith(b"\xff\xd8"):
                    return _strip_jpeg(data, exif)
                if data.startswith(_PNG):
                    return _strip_png(data, exif)
                if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
                    return _strip_webp(data, exif)
            except (ValueError, IndexError, struct.error):
                pass  # oddly built, yet Pillow can open it
            # Anything else: keep what /predict would decode, and nothing more.
            output = io.BytesIO()
            ImageOps.exif_transpose(image).convert("RGB").save(output, "PNG")
            return output.getvalue()
    except Image.DecompressionBombError as exc:
        raise ValueError("the image is too large") from exc
    except (OSError, SyntaxError) as exc:
        raise ValueError("not a readable image") from exc


def _strip_jpeg(data: bytes, exif: bytes) -> bytes:
    kept = [data[:2]]
    if exif:
        payload = b"Exif\x00\x00" + exif
        kept.append(b"\xff\xe1" + struct.pack(">H", len(payload) + 2) + payload)
    position = 2
    while True:
        if data[position] != 0xFF:
            raise ValueError("not a readable image")
        marker = data[position + 1]
        if marker == 0xFF:  # fill byte
            position += 1
            continue
        if marker == 0xD9:
            kept.append(b"\xff\xd9")
            return b"".join(kept)  # phones append previews and videos after this
        end = position + 2 + struct.unpack_from(">H", data, position + 2)[0]
        segment = data[position:end]
        # Kept: JFIF, the colour profile and Adobe's colour transform.
        application = 0xE0 <= marker <= 0xEF
        wanted = marker in (0xE0, 0xEE) or segment[4:].startswith(b"ICC_PROFILE\x00")
        if marker != 0xFE and (not application or wanted):
            kept.append(segment)
        position = end
        if marker == 0xDA:  # compressed pixels follow, up to the next real marker
            start = position
            while True:
                position = data.find(b"\xff", position)
                if position < 0 or position + 1 >= len(data):
                    kept.append(data[start:])  # no end marker; nothing follows
                    return b"".join(kept)
                if data[position + 1] == 0 or 0xD0 <= data[position + 1] <= 0xD7:
                    position += 2
                    continue
                break
            kept.append(data[start:position])


def _strip_png(data: bytes, exif: bytes) -> bytes:
    kept = [_PNG]
    position = len(_PNG)
    while True:
        length, kind = struct.unpack_from(">I4s", data, position)
        end = position + 12 + length
        if end > len(data):
            raise ValueError("the image is incomplete")
        if kind not in _PNG_METADATA:
            kept.append(data[position:end])
        if kind == b"IHDR" and exif:
            chunk = b"eXIf" + exif
            kept.append(struct.pack(">I", len(exif)) + chunk + struct.pack(">I", zlib.crc32(chunk)))
        if kind == b"IEND":
            return b"".join(kept)
        position = end


def _strip_webp(data: bytes, exif: bytes) -> bytes:
    kept = []
    position = 12
    while position + 8 <= len(data):
        kind, length = struct.unpack_from("<4sI", data, position)
        end = position + 8 + length + length % 2
        chunk = data[position:end]
        if kind == b"VP8X":
            flags = chunk[8] & ~0x0C | (0x08 if exif else 0)  # 8: has EXIF, 4: has XMP
            chunk = chunk[:8] + bytes([flags]) + chunk[9:]
        if kind not in (b"EXIF", b"XMP "):
            kept.append(chunk)
        position = end
    if exif:
        kept.append(b"EXIF" + struct.pack("<I", len(exif)) + exif + b"\x00" * (len(exif) % 2))
    body = b"WEBP" + b"".join(kept)
    return b"RIFF" + struct.pack("<I", len(body)) + body
