"""Abre imágenes de casi cualquier formato y las convierte a RGBA.

El formato se reconoce por el contenido, no por la extensión.
"""

from io import BytesIO
from pathlib import Path

import resvg_py
from PIL import Image, ImageOps
from pillow_heif import register_heif_opener

register_heif_opener()  # HEIC/HEIF: fotos de iPhone


def open_rgba(path: Path) -> Image.Image:
    """Devuelve la imagen en RGBA. Lanza ValueError si no se puede leer."""
    path = Path(path).expanduser()
    if not path.is_file():
        raise ValueError("el archivo no existe")
    data = path.read_bytes()
    try:
        if b"<svg" in data[:4096].lower():
            # Los SVG son vectoriales: hay que dibujarlos a un tamaño concreto.
            data = bytes(resvg_py.svg_to_bytes(svg_string=data.decode(), width=512))
        with Image.open(BytesIO(data)) as image:
            # Endereza las fotos de móvil. De un GIF se usa el primer fotograma.
            return ImageOps.exif_transpose(image).convert("RGBA")
    except (OSError, ValueError, SyntaxError, Image.DecompressionBombError) as error:
        raise ValueError("no es una imagen compatible o está dañada") from error
