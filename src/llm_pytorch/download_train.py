"""Monta el dataset de entrenamiento y el examen con fuentes públicas.

Uso: uv run python -m llm_pytorch.download_train

Se puede cortar y volver a lanzar: lo descargado no se vuelve a descargar.
- data/exam_images: fotos reales (fanart, anime, peluches) SOLO para medir.
- data/train_images: varias imágenes por especie, sin nada que esté en el examen.
"""

import json
import re
import shutil
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from pathlib import Path

import pyarrow.parquet as pq
import requests
import resvg_py
from PIL import Image, ImageOps

from llm_pytorch.dataset import (
    DATA_DIR,
    EXAM_DIR,
    EXTRA_DIR,
    TRAIN_DIR,
    VAL_DIR,
    load_labels,
)
from llm_pytorch.image_store import Seen, clean, fingerprint, is_badly_cut, save

DOWNLOADS = DATA_DIR / "downloads"

HF = "https://huggingface.co/datasets"
BULBAPEDIA = f"{HF}/JJMack/pokemon-classification-gen1-9/resolve/main"
REAL_PHOTOS = f"{HF}/Dusduo/1stGen-Pokemon-Images/resolve/main/data"
PARQUETS = {
    "bulbapedia-train.parquet": f"{BULBAPEDIA}/train.parquet",
    "bulbapedia-validation.parquet": f"{BULBAPEDIA}/validation.parquet",
    "bulbapedia-test.parquet": f"{BULBAPEDIA}/test.parquet",
    "real-test.parquet": f"{REAL_PHOTOS}/test-00000-of-00001.parquet",
    **{
        f"real-train-{i}.parquet": f"{REAL_PHOTOS}/train-0000{i}-of-00004.parquet" for i in range(4)
    },
}

SPRITES = "https://raw.githubusercontent.com/PokeAPI/sprites/master/sprites/pokemon"
# Los renders de HOME no están a propósito: son los de val_images.
STYLES = {
    "shiny": "other/official-artwork/shiny/{id}.png",
    "dream": "other/dream-world/{id}.svg",
    "3d": "other/showdown/{id}.gif",
    "3d-back": "other/showdown/back/{id}.gif",
    "pixel": "versions/generation-v/black-white/{id}.png",
    "pixel-back": "versions/generation-v/black-white/back/{id}.png",
}

# Solo hay fotos reales de la primera generación: con un tope no desequilibran el resto.
MAX_REAL_PER_SPECIES = 25


def to_rgba(data: bytes) -> Image.Image:
    with Image.open(BytesIO(data)) as image:
        # En los GIF, el fotograma central suele tener una pose distinta al primero.
        image.seek(getattr(image, "n_frames", 1) // 2)
        try:
            image = ImageOps.exif_transpose(image)
        except SyntaxError:
            pass  # metadatos EXIF corruptos: la imagen se lee igual, sin enderezar
        return image.convert("RGBA")


def download_parquets() -> None:
    DOWNLOADS.mkdir(parents=True, exist_ok=True)
    for name, url in PARQUETS.items():
        path = DOWNLOADS / name
        if path.is_file():
            continue
        print(f"Descargando {name}...", flush=True)
        partial = path.with_suffix(".part")
        with requests.get(url, stream=True, timeout=60) as response:
            response.raise_for_status()
            with partial.open("wb") as file:
                shutil.copyfileobj(response.raw, file, 1 << 20)
        partial.rename(path)


def read_rows(name: str, columns: list[str]):
    """Lee el parquet a trozos: entero no cabe en la memoria."""
    for batch in pq.ParquetFile(DOWNLOADS / name).iter_batches(32, columns=columns):
        yield from batch.to_pylist()


def real_photo_ids(names: list[str]) -> list[int]:
    """Número de Pokédex de cada clase del dataset de fotos reales."""

    def simple(name: str) -> str:
        return re.sub("[^a-z0-9]", "", name.lower().replace("♀", "f").replace("♂", "m"))

    ids = {simple(name): i for i, name in enumerate(names, start=1)}
    metadata = pq.ParquetFile(DOWNLOADS / "real-test.parquet").schema_arrow.metadata
    features = json.loads(metadata[b"huggingface"])["info"]["features"]
    return [ids[simple(name)] for name in features["label"]["names"]]


def build_exam(ids: list[int]) -> None:
    done = EXAM_DIR / ".completo"
    if done.is_file():
        return
    print("Preparando el examen (quitar fondos tarda unos 10 minutos)...", flush=True)
    for i, row in enumerate(read_rows("real-test.parquet", ["image", "label"])):
        pokemon_id, name = ids[row["label"]], f"real-{i}"
        if (EXAM_DIR / f"{pokemon_id:03}" / f"{name}.webp").is_file():
            continue
        try:
            image = clean(to_rgba(row["image"]["bytes"]))
        except (OSError, ValueError, SyntaxError) as error:
            print(f"  Se omite {name}: {error}")
            continue
        # No se descartan los recortes malos: el examen mide lo que pasará de verdad.
        save(image, EXAM_DIR, pokemon_id, name)
    done.touch()


class TrainBuilder:
    def __init__(self) -> None:
        self.exam, self.train = Seen(), Seen()
        self.exam.add_folder(EXAM_DIR)
        self.train.add_folder(EXTRA_DIR)
        for path in VAL_DIR.glob("*.png"):
            self.exam.add(int(path.stem), fingerprint(Image.open(path).convert("RGBA")))
        for path in TRAIN_DIR.glob("*.png"):
            self.train.add(int(path.stem), fingerprint(Image.open(path).convert("RGBA")))
        self.stats: Counter[str] = Counter()

    def add(self, data: bytes, pokemon_id: int, name: str) -> bool:
        """Guarda la imagen si se lee, está bien recortada y no está repetida."""
        if (EXTRA_DIR / f"{pokemon_id:03}" / f"{name}.webp").is_file():
            self.stats["ya estaba"] += 1
            return True
        try:
            original = to_rgba(data)
            image = clean(original)
        except (OSError, ValueError, SyntaxError):
            self.stats["no se puede leer"] += 1
            return False
        print_ = fingerprint(image)
        if is_badly_cut(original, image):
            self.stats["mal recortada"] += 1
        elif self.exam.has(pokemon_id, print_):
            self.stats["está en el examen"] += 1
        elif self.train.has(pokemon_id, print_):
            self.stats["repetida"] += 1
        else:
            save(image, EXTRA_DIR, pokemon_id, name)
            self.train.add(pokemon_id, print_)
            self.stats["nueva"] += 1
            return True
        return False

    def report(self, source: str) -> None:
        print(
            f"{source}: " + ", ".join(f"{n} {what}" for what, n in self.stats.most_common()),
            flush=True,
        )
        self.stats.clear()


def add_bulbapedia(builder: TrainBuilder, species: int) -> None:
    for split in ("train", "validation", "test"):
        for row in read_rows(f"bulbapedia-{split}.parquet", ["file_name", "image_data", "label"]):
            stem = Path(row["file_name"]).stem
            if not 1 <= row["label"] <= species or "home" in stem.lower():
                continue  # HOME es la validación
            image = row["image_data"]
            data = image["bytes"] if isinstance(image, dict) else image
            builder.add(data, row["label"], "bulba-" + re.sub(r"[^\w-]", "", stem))
    builder.report("Bulbapedia")


def fetch_sprite(job: tuple[str, int]) -> None:
    """Deja el sprite en disco. Un archivo vacío significa que no existe."""
    style, pokemon_id = job
    cache = DOWNLOADS / "pokeapi" / style / str(pokemon_id)
    if cache.is_file():
        return
    try:
        response = requests.get(f"{SPRITES}/{STYLES[style].format(id=pokemon_id)}", timeout=30)
    except requests.RequestException:
        return  # se reintenta la próxima vez
    if response.status_code not in (200, 404):
        return
    data = response.content if response.ok else b""
    if data and STYLES[style].endswith(".svg"):
        data = bytes(resvg_py.svg_to_bytes(svg_string=data.decode(), width=512))
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_bytes(data)


def add_pokeapi(builder: TrainBuilder, species: int) -> None:
    jobs = [(style, i) for style in STYLES for i in range(1, species + 1)]
    with ThreadPoolExecutor(8) as pool:
        list(pool.map(fetch_sprite, jobs))
    for style, pokemon_id in jobs:
        cache = DOWNLOADS / "pokeapi" / style / str(pokemon_id)
        if not cache.is_file():
            builder.stats["no se pudo descargar"] += 1
        elif not cache.stat().st_size:
            builder.stats["no existe"] += 1
        else:
            builder.add(cache.read_bytes(), pokemon_id, f"pokeapi-{style}")
    builder.report("PokeAPI")


def add_real_photos(builder: TrainBuilder, ids: list[int]) -> None:
    print("Fotos reales (quitar fondos tarda unos 20 minutos)...", flush=True)
    total: Counter[int] = Counter()
    for split in range(4):
        rows = read_rows(f"real-train-{split}.parquet", ["image", "label"])
        for i, row in enumerate(rows):
            pokemon_id = ids[row["label"]]
            if total[pokemon_id] < MAX_REAL_PER_SPECIES:
                total[pokemon_id] += builder.add(
                    row["image"]["bytes"], pokemon_id, f"real-{split}-{i}"
                )
    builder.report("Fotos reales")


def main() -> None:
    names = load_labels()["name"].tolist()
    download_parquets()
    ids = real_photo_ids(names)
    build_exam(ids)
    builder = TrainBuilder()
    add_bulbapedia(builder, len(names))
    add_pokeapi(builder, len(names))
    add_real_photos(builder, ids)

    counts = [
        1 + len(list((EXTRA_DIR / f"{i:03}").glob("*.webp"))) for i in range(1, len(names) + 1)
    ]
    print(
        f"\nEntrenamiento: {sum(counts)} imágenes | por especie: "
        f"mínimo {min(counts)}, mediana {sorted(counts)[len(counts) // 2]}, máximo {max(counts)}"
    )
    print(f"Examen: {len(list(EXAM_DIR.glob('*/*.webp')))} fotos reales")
    print(f"Ya puedes borrar {DOWNLOADS}")


if __name__ == "__main__":
    main()
