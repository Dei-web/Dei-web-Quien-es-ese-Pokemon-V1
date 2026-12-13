"""Dice qué Pokémon aparece en una imagen.

Uso: uv run python -m llm_pytorch.predict foto.png
"""

import argparse
from pathlib import Path

import torch

from llm_pytorch.background import has_background, remove_background
from llm_pytorch.dataset import build_transform, center_on_white
from llm_pytorch.image_io import open_rgba
from llm_pytorch.model import load_checkpoint
from llm_pytorch.training import CHECKPOINT


@torch.inference_mode()
def predict(model, names: list[str], path: Path, k: int = 3) -> list[tuple[str, float]]:
    rgba = open_rgba(path)
    if has_background(rgba):
        rgba = remove_background(rgba)
    image = build_transform(train=False)(center_on_white(rgba)).unsqueeze(0)
    top = model(image).softmax(dim=1)[0].topk(k)
    return [(names[i], p) for p, i in zip(top.values.tolist(), top.indices.tolist())]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("images", nargs="+", type=Path)
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT)
    args = parser.parse_args()

    model, names = load_checkpoint(args.checkpoint)
    for path in args.images:
        print(path)
        try:
            results = predict(model, names, path)
        except ValueError as error:
            print(f"  No se pudo leer: {error}")
            continue
        for name, probability in results:
            print(f"  {name:<20} {probability:.1%}")


if __name__ == "__main__":
    main()
