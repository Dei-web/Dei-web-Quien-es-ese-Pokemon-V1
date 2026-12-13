"""Quita el fondo de una imagen para dejar solo al Pokémon.

El clasificador solo ha visto fondos blancos, así que con un escenario detrás
falla casi siempre.
"""

from functools import cache

import numpy as np
from PIL import Image
from rembg import new_session, remove


@cache
def _session():
    # u2netp pesa 4 MB y se descarga solo la primera vez (en ~/.u2net).
    return new_session("u2netp")


def has_background(image: Image.Image) -> bool:
    """False si la imagen ya tiene transparencia o el borde es casi blanco."""
    pixels = np.asarray(image.convert("RGBA"))
    if (pixels[..., 3] < 128).mean() > 0.01:
        return False
    rgb = pixels[..., :3]
    border = np.concatenate([rgb[0], rgb[-1], rgb[:, 0], rgb[:, -1]])
    return (border.min(axis=1) > 240).mean() < 0.9


def remove_background(image: Image.Image) -> Image.Image:
    """Devuelve la imagen en RGBA sin fondo, o tal cual si no detecta nada."""
    result = remove(image, session=_session())
    # Descarta los restos casi transparentes, que estropearían el recorte.
    alpha = result.getchannel("A").point(lambda a: a if a > 25 else 0)
    if alpha.getbbox() is None:
        return image
    result.putalpha(alpha)
    return result
