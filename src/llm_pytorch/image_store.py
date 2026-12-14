"""Guarda imágenes ya limpias en carpetas por especie: `train_images/025/pokeapi-x.webp`.

Se guardan sin fondo, recortadas y a 256 px como mucho, para que entrenar sea rápido
y el modelo vea lo mismo que verá al predecir.
"""

from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

from llm_pytorch.background import has_background, remove_background
from llm_pytorch.dataset import center_on_white

MAX_SIDE = 256
HASH_SIDE = 16
# Bits distintos (de 256) por debajo de los cuales dos imágenes son la misma.
MAX_DISTANCE = 16
# Si al quitar el fondo queda menos que esto, el recorte ha salido mal.
MIN_VISIBLE = 0.08


def clean(image: Image.Image) -> Image.Image:
    """Quita el fondo igual que predict.py, recorta y reduce."""
    if has_background(image):
        image = remove_background(image)
    image = image.crop(image.getchannel("A").getbbox())
    image.thumbnail((MAX_SIDE, MAX_SIDE), Image.Resampling.LANCZOS)
    return image


def is_badly_cut(original: Image.Image, cleaned: Image.Image) -> bool:
    if not has_background(original):
        return False
    scale = min(1, MAX_SIDE / max(original.size))
    visible = (np.asarray(cleaned.getchannel("A")) > 128).sum()
    return visible < MIN_VISIBLE * original.width * original.height * scale**2


def fingerprint(image: Image.Image) -> np.ndarray:
    """Huella de 256 bits que apenas cambia si se reescala o recomprime la imagen."""
    gray = center_on_white(image).convert("L")
    pixels = np.asarray(gray.resize((HASH_SIDE + 1, HASH_SIDE), Image.Resampling.LANCZOS))
    return (pixels[:, 1:] > pixels[:, :-1]).ravel()


class Seen:
    """Recuerda las huellas de cada especie para descartar imágenes repetidas."""

    def __init__(self) -> None:
        self._prints: dict[int, list[np.ndarray]] = defaultdict(list)

    def add(self, pokemon_id: int, print_: np.ndarray) -> None:
        self._prints[pokemon_id].append(print_)

    def has(self, pokemon_id: int, print_: np.ndarray) -> bool:
        known = self._prints[pokemon_id]
        return bool(known) and (np.array(known) != print_).sum(axis=1).min() <= MAX_DISTANCE

    def add_folder(self, folder: Path) -> None:
        """Carga una carpeta con una subcarpeta por especie."""
        for path in sorted(folder.glob("*/*.webp")):
            with Image.open(path) as image:
                self.add(int(path.parent.name), fingerprint(image.convert("RGBA")))


def save(image: Image.Image, folder: Path, pokemon_id: int, name: str) -> Path:
    path = folder / f"{pokemon_id:03}" / f"{name}.webp"
    path.parent.mkdir(parents=True, exist_ok=True)
    # Con otro nombre hasta terminar: si se corta a medias, no queda un archivo roto.
    partial = path.with_suffix(".part")
    image.save(partial, "WEBP", quality=90)
    partial.rename(path)
    return path
