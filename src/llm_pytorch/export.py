"""Exporta el modelo entrenado a export/, para usarlo sin PyTorch.

Uso: uv run python -m llm_pytorch.export
"""

import json
import shutil
from pathlib import Path

import torch
from rembg import new_session

from llm_pytorch.dataset import DATA_DIR
from llm_pytorch.model import load_checkpoint
from llm_pytorch.training import CHECKPOINT

EXPORT_DIR = DATA_DIR.parent / "export"


def main() -> None:
    EXPORT_DIR.mkdir(exist_ok=True)
    model, names = load_checkpoint(CHECKPOINT)
    torch.onnx.export(
        model,
        (torch.zeros(1, 3, 224, 224),),
        EXPORT_DIR / "pokemon.onnx",
        input_names=["image"],
        output_names=["scores"],
        dynamo=True,
        external_data=False,  # todo en un solo archivo
    )
    (EXPORT_DIR / "names.json").write_text(json.dumps(names))

    # El modelo que quita el fondo también hace falta en la API.
    new_session("u2netp")  # lo descarga si no está
    shutil.copyfile(Path.home() / ".u2net" / "u2netp.onnx", EXPORT_DIR / "u2netp.onnx")
    print(f"Exportado en {EXPORT_DIR}")


if __name__ == "__main__":
    main()
