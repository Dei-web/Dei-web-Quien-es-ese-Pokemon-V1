"""Descarga una segunda imagen de cada Pokémon (render 3D de HOME) para validar.

Uso: uv run python -m llm_pytorch.download_val
"""

from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from pathlib import Path

import pandas as pd
import requests
from PIL import Image

from llm_pytorch.dataset import DATA_DIR, VAL_DIR

URL = (
    "https://raw.githubusercontent.com/PokeAPI/sprites/master"
    "/sprites/pokemon/other/home/{id}.png"
)


def download(pokemon_id: int, path: Path) -> str | None:
    """Devuelve None si todo va bien, o el motivo del fallo."""
    if path.is_file():
        return None
    try:
        response = requests.get(URL.format(id=pokemon_id), timeout=30)
        response.raise_for_status()
        image = Image.open(BytesIO(response.content)).convert("RGBA")
    except (requests.RequestException, OSError) as error:
        return f"{path.name}: {error}"
    image.resize((256, 256), Image.Resampling.LANCZOS).save(path)
    return None


def main() -> None:
    labels = pd.read_csv(DATA_DIR / "labels.csv")
    VAL_DIR.mkdir(parents=True, exist_ok=True)
    paths = [VAL_DIR / name for name in labels["file"]]
    with ThreadPoolExecutor(8) as pool:
        errors = [e for e in pool.map(download, labels["id"], paths) if e]
    print(f"Imágenes de validación: {len(paths) - len(errors)}/{len(paths)} en {VAL_DIR}")
    for error in errors:
        print("  Falló", error)


if __name__ == "__main__":
    main()
