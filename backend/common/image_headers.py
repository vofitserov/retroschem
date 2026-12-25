"""Pure-stdlib image header dimension readers and data-URL byte decoder.

Algorithm stage: Shared Common Infrastructure (pure-stdlib image header and data-URL parsing).

Zero heavy dependencies (`cv2`, `numpy`, `PIL` are never imported here) so callers
such as `backend.fullres_previews`, `backend.storage_payments`, `backend.training_browser`,
and `training.pipeline.catalog` stay cold-start safe.
"""

from __future__ import annotations

import base64
import struct
from pathlib import Path
from typing import Optional, Tuple, Union


def parse_png_dimensions(png_bytes: bytes) -> Optional[Tuple[int, int]]:
    """Parse `(width, height)` directly from a PNG `IHDR` chunk header in O(1) time.

    Algorithm stage: Shared Common Infrastructure (pure-stdlib image header and data-URL parsing).
    Inputs: `png_bytes` raw byte prefix (at least 24 bytes starting with the PNG signature).
    Outputs: `(width, height)` integer tuple if valid PNG `IHDR` header, otherwise `None`.
    """
    if len(png_bytes) < 24 or png_bytes[:8] != b"\x89PNG\r\n\x1a\n":
        return None
    if png_bytes[12:16] != b"IHDR":
        return None
    w, h = struct.unpack(">II", png_bytes[16:24])
    return int(w), int(h)


def parse_jpeg_dimensions(jpeg_bytes: bytes) -> Optional[Tuple[int, int]]:
    """Scan JPEG markers in pure Python to extract `(width, height)` from the SOF segment.

    Algorithm stage: Shared Common Infrastructure (pure-stdlib image header and data-URL parsing).
    Inputs: `jpeg_bytes` raw JPEG stream or header prefix starting with SOI marker `0xFFD8`.
    Outputs: `(width, height)` integer tuple from the first SOF marker before SOS, or `None`.
    """
    n = len(jpeg_bytes)
    if n < 4 or jpeg_bytes[:2] != b"\xff\xd8":
        return None
    i = 2
    while i + 3 < n:
        if jpeg_bytes[i] != 0xFF:
            i += 1
            continue
        while i < n and jpeg_bytes[i] == 0xFF:
            i += 1
        if i >= n:
            break
        marker = jpeg_bytes[i]
        i += 1
        if marker in (0xD8, 0xD9) or (0xD0 <= marker <= 0xD7) or marker == 0x01:
            continue
        if marker == 0xDA:  # Start of Scan — no SOF beyond this
            break
        if i + 2 > n:
            break
        seg_len = struct.unpack(">H", jpeg_bytes[i : i + 2])[0]
        if seg_len < 2 or i + seg_len > n:
            break
        # SOF0..SOF3, SOF5..SOF7, SOF9..SOF11, SOF13..SOF15
        if marker in (0xC0, 0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xC7, 0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF):
            if i + 7 <= n:
                h, w = struct.unpack(">HH", jpeg_bytes[i + 3 : i + 7])
                return int(w), int(h)
            break
        i += seg_len
    return None


def decode_data_url_bytes(data_url: Optional[str]) -> Optional[bytes]:
    """Decode raw bytes from the base64 payload of a `data:<mime>;base64,...` URL.

    Algorithm stage: Shared Common Infrastructure (pure-stdlib image header and data-URL parsing).
    Inputs: Optional `data_url` string containing a comma-delimited base64 payload.
    Outputs: Decoded `bytes` object on success, or `None` if input is empty, malformed,
        or fails base64 decoding.
    """
    if not data_url or "," not in data_url:
        return None
    try:
        return base64.b64decode(data_url.split(",", 1)[1])
    except Exception:
        return None


def read_image_dimensions_header(path: Union[Path, str]) -> Tuple[int, int]:
    """Read `(width, height)` from a PNG or JPEG file header without decoding image pixels.

    Algorithm stage: Shared Common Infrastructure (pure-stdlib image header and data-URL parsing).
    Inputs: Filesystem `path` (`Path` or `str`) to an image file.
    Outputs: `(width, height)` integer tuple parsed from the initial 64 KB (or full JPEG
        file when EXIF/APP headers exceed 64 KB), or `(0, 0)` on I/O or format failure.
    """
    p = Path(path)
    try:
        with open(p, "rb") as fh:
            head = fh.read(65536)
    except OSError:
        return (0, 0)

    dims = parse_png_dimensions(head)
    if dims is not None:
        return dims

    dims = parse_jpeg_dimensions(head)
    if dims is not None:
        return dims

    # Rare fallback: JPEG with large EXIF/APP segment exceeding 64 KB
    if head[:2] == b"\xff\xd8":
        try:
            dims = parse_jpeg_dimensions(p.read_bytes())
            if dims is not None:
                return dims
        except OSError:
            pass
    return (0, 0)


__all__ = [
    "decode_data_url_bytes",
    "parse_jpeg_dimensions",
    "parse_png_dimensions",
    "read_image_dimensions_header",
]
