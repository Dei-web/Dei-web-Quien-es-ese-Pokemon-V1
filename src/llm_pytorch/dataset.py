"""Dataset de Pokémon: imagen -> nombre (una clase por especie).

Se entrena con las ilustraciones (small_images) y con las imágenes extra de cada
especie (train_images). Se mide con dos conjuntos que nunca se entrenan: los renders
de HOME (val_images) y fotos reales de internet (exam_images).
"""

from pathlib import Path

import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset, Sampler
from torchvision.transforms import v2

from llm_pytorch.image_io import open_rgba

DATA_DIR = Path(__file__).resolve().parents[2] / "data"
TRAIN_DIR = DATA_DIR / "small_images"
VAL_DIR = DATA_DIR / "val_images"
# Una subcarpeta por especie: las crean download_train.py y add_images.py.
EXTRA_DIR = DATA_DIR / "train_images"
EXAM_DIR = DATA_DIR / "exam_images"

# Normalización de ImageNet, la que espera MobileNetV3 preentrenado.
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]


def build_transform(train: bool, image_size: int = 224) -> v2.Compose:
    steps: list = [v2.ToImage()]
    if train:
        # Aumento fuerte: es la única variedad que ve el modelo de cada especie.
        # El tono cambia poco porque el color ayuda a distinguirlas.
        steps += [
            v2.RandomHorizontalFlip(),
            v2.RandomAffine(degrees=20, scale=(0.8, 1.1), shear=10, fill=255),
            v2.RandomPerspective(distortion_scale=0.3, p=0.5, fill=255),
            v2.RandomResizedCrop(image_size, scale=(0.5, 1.0), antialias=True),
            v2.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.02),
        ]
    else:
        # Se redimensiona sin recortar: los dibujos llegan hasta el borde.
        steps.append(v2.Resize((image_size, image_size), antialias=True))
    steps += [v2.ToDtype(torch.float32, scale=True), v2.Normalize(MEAN, STD)]
    if train:
        steps.append(v2.RandomErasing(p=0.25, scale=(0.02, 0.15)))
    return v2.Compose(steps)


def load_rgb(path: Path) -> Image.Image:
    """Abre una imagen, sobre fondo blanco y centrada en un cuadrado."""
    return center_on_white(open_rgba(path))


def center_on_white(rgba: Image.Image) -> Image.Image:
    # Recorta el margen transparente para que todas ocupen un tamaño parecido.
    rgba = rgba.crop(rgba.getchannel("A").getbbox())
    side = round(max(rgba.size) * 1.05)
    canvas = Image.new("RGBA", (side, side), "white")
    canvas.alpha_composite(rgba, ((side - rgba.width) // 2, (side - rgba.height) // 2))
    return canvas.convert("RGB")


def load_labels() -> pd.DataFrame:
    return pd.read_csv(DATA_DIR / "labels.csv")


class PokemonDataset(Dataset):
    """Devuelve (imagen [3, H, W], clase). La clase es la fila de labels.csv."""

    def __init__(self, labels: pd.DataFrame, images_dir: Path, transform=None):
        self.names = labels["name"].tolist()
        self.paths = [Path(images_dir) / name for name in labels["file"]]
        self.transform = transform or build_transform(train=False)

        missing = [p.name for p in self.paths if not p.is_file()]
        if missing:
            raise FileNotFoundError(
                f"Faltan {len(missing)} imágenes en {images_dir}: {missing[:5]}. "
                "Las de validación se bajan con: "
                "uv run python -m llm_pytorch.download_val"
            )

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        return self.transform(load_rgb(self.paths[idx])), idx


class FolderDataset(Dataset):
    """Imágenes en subcarpetas por especie: `025/loquesea.webp`. La clase es id - 1."""

    def __init__(self, images_dir: Path, transform=None):
        self.paths = sorted(Path(images_dir).glob("*/*.webp"))
        self.targets = [int(path.parent.name) - 1 for path in self.paths]
        self.transform = transform or build_transform(train=False)

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        return self.transform(load_rgb(self.paths[idx])), self.targets[idx]


class TrainDataset(FolderDataset):
    """Las ilustraciones originales más todas las imágenes extra."""

    def __init__(self, labels: pd.DataFrame, transform=None):
        super().__init__(EXTRA_DIR, transform)
        originals = PokemonDataset(labels, TRAIN_DIR)
        self.names = originals.names
        self.paths = originals.paths + self.paths
        self.targets = list(range(len(originals))) + self.targets


class BalancedSampler(Sampler[int]):
    """En cada época toma las mismas imágenes de cada especie, elegidas al azar.

    Sin esto, las especies con más fotos (la primera generación) saldrían más y el
    modelo tendería a responderlas. También fija lo que dura una época.
    """

    def __init__(self, targets: list[int], per_species: int):
        self.by_species: dict[int, list[int]] = {}
        for index, target in enumerate(targets):
            self.by_species.setdefault(target, []).append(index)
        self.per_species = per_species

    def __len__(self) -> int:
        return len(self.by_species) * self.per_species

    def __iter__(self):
        chosen = []
        for indices in self.by_species.values():
            # Si la especie tiene menos imágenes de las pedidas, se repiten (con otro aumento).
            repeats = -(-self.per_species // len(indices))
            order = torch.cat([torch.randperm(len(indices)) for _ in range(repeats)])
            chosen += [indices[i] for i in order[: self.per_species].tolist()]
        yield from (chosen[i] for i in torch.randperm(len(chosen)).tolist())


def get_dataloaders(
    batch_size: int = 64, num_workers: int = 2, per_species: int = 12
) -> tuple[DataLoader, DataLoader, DataLoader]:
    """Devuelve entrenamiento, validación (renders de HOME) y examen (fotos reales)."""
    labels = load_labels()
    train_ds = TrainDataset(labels, build_transform(train=True))
    val_ds = PokemonDataset(labels, VAL_DIR)
    exam_ds = FolderDataset(EXAM_DIR)
    if len(train_ds) == len(labels) or not len(exam_ds):
        raise FileNotFoundError(
            "Faltan las imágenes extra o el examen. Se preparan con: "
            "uv run python -m llm_pytorch.download_train"
        )
    sampler = BalancedSampler(train_ds.targets, per_species)
    return (
        # persistent_workers: evita relanzar los procesos en cada época.
        DataLoader(
            train_ds,
            batch_size,
            sampler=sampler,
            num_workers=num_workers,
            persistent_workers=num_workers > 0,
        ),
        # Sin persistent_workers: sus procesos no ocupan memoria mientras se entrena.
        DataLoader(val_ds, batch_size, num_workers=num_workers),
        DataLoader(exam_ds, batch_size, num_workers=num_workers),
    )


if __name__ == "__main__":
    train_loader, val_loader, exam_loader = get_dataloaders()
    images, targets = next(iter(train_loader))
    print(
        f"Train: {len(train_loader.dataset)} ({len(train_loader.sampler)} por época) | "
        f"Val: {len(val_loader.dataset)} | Examen: {len(exam_loader.dataset)}"
    )
    print(f"Batch: {tuple(images.shape)} | Clases: {tuple(targets.shape)}")
