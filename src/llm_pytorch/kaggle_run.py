"""Entrena en la GPU gratuita de Kaggle sin salir de la terminal.

Uso: uv run python -m llm_pytorch.kaggle_run data      # sube las imágenes (si cambian)
     uv run python -m llm_pytorch.kaggle_run train     # sube el código y entrena
     uv run python -m llm_pytorch.kaggle_run status    # ¿ha terminado?
     uv run python -m llm_pytorch.kaggle_run pull      # descarga el modelo

Lo que se añade a `train` se pasa a training.py: `... train --epochs 30`.
Antes hay que iniciar sesión una vez con: uv run kaggle auth login
Todo se sube como privado: las imágenes tienen derechos de autor.
"""

import argparse
import base64
import io
import json
import subprocess
import sys
import zipfile
from pathlib import Path

from llm_pytorch.dataset import (
    DATA_DIR,
    EXAM_DIR,
    EXTRA_DIR,
    TRAIN_DIR,
    VAL_DIR,
)

ROOT = DATA_DIR.parent
STAGING = DATA_DIR / "downloads" / "kaggle"
DATASET = "pokedex-images"
KERNEL = "pokedex-training"
MODEL = "pokemon-v2.pt"

# Lo que se ejecuta en Kaggle. Lleva dentro el código del proyecto, porque un
# `kernels push` solo admite un archivo.
RUNNER = """\
import base64, io, os, shutil, subprocess, sys, zipfile
from pathlib import Path

INPUT, PROJECT, OUTPUT = Path("/kaggle/input"), Path("/tmp/pokedex"), Path("/kaggle/working")
CODE = "{code}"
ARGS = {args!r}

import torch
if not torch.cuda.is_available():
    sys.exit("Kaggle no ha asignado GPU: verifica tu teléfono y revisa la cuota semanal.")

zipfile.ZipFile(io.BytesIO(base64.b64decode(CODE))).extractall(PROJECT)
labels = next(INPUT.rglob("labels.csv"), None)
if labels:
    shutil.copytree(labels.parent, PROJECT / "data")  # /tmp es más rápido que /kaggle/input
else:
    zipfile.ZipFile(next(INPUT.rglob("*.zip"))).extractall(PROJECT / "data")

subprocess.run([sys.executable, "-m", "pip", "install", "-q", "pillow-heif", "resvg-py"], check=True)
subprocess.run(
    [sys.executable, "-u", "-m", "llm_pytorch.training", "--output", str(OUTPUT / "{model}"), *ARGS],
    env={{**os.environ, "PYTHONPATH": str(PROJECT / "src")}},
    check=True,
)
"""


def kaggle(*args: str, check: bool = True, quiet: bool = False) -> subprocess.CompletedProcess:
    command = [str(Path(sys.executable).with_name("kaggle")), *args]
    result = subprocess.run(command, check=False, capture_output=quiet, text=True)
    if check and result.returncode:
        sys.exit(result.returncode)
    return result


def username() -> str:
    output = kaggle("config", "view", check=False, quiet=True).stdout
    for line in output.splitlines():
        key, _, value = line.strip("- ").partition(":")
        if key == "username" and value.strip() not in ("", "None"):
            return value.strip()
    sys.exit("No has iniciado sesión en Kaggle. Hazlo con: uv run kaggle auth login")


def write_json(path: Path, content: dict) -> None:
    path.write_text(json.dumps(content, indent=2))


def push_data(user: str) -> None:
    folder = STAGING / "data"
    folder.mkdir(parents=True, exist_ok=True)
    files = [DATA_DIR / "labels.csv"]
    files += [p for d in (TRAIN_DIR, VAL_DIR) for p in sorted(d.glob("*.png"))]
    files += [p for d in (EXTRA_DIR, EXAM_DIR) for p in sorted(d.glob("*/*.webp"))]
    # Un solo zip sin comprimir: Kaggle lo descomprime al recibirlo.
    with zipfile.ZipFile(folder / "images.zip", "w") as archive:
        for path in files:
            archive.write(path, path.relative_to(DATA_DIR))
    size = (folder / "images.zip").stat().st_size / 1e6
    print(f"{len(files) - 1} imágenes, {size:.0f} MB")

    name = f"{user}/{DATASET}"
    write_json(
        folder / "dataset-metadata.json",
        {"title": "Pokedex images", "id": name, "licenses": [{"name": "copyright-authors"}]},
    )
    if kaggle("datasets", "status", name, check=False, quiet=True).returncode:
        kaggle("datasets", "create", "-p", str(folder))
    else:
        kaggle("datasets", "version", "-p", str(folder), "-m", f"{len(files) - 1} imágenes")
    print("Kaggle tarda unos minutos en procesarlas antes de poder entrenar.")


def write_kernel(user: str, training_args: list[str]) -> Path:
    folder = STAGING / "kernel"
    folder.mkdir(parents=True, exist_ok=True)
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        for path in sorted((ROOT / "src").rglob("*.py")):
            archive.write(path, path.relative_to(ROOT))
    code = base64.b64encode(buffer.getvalue()).decode()
    (folder / "run.py").write_text(RUNNER.format(code=code, args=training_args, model=MODEL))
    write_json(
        folder / "kernel-metadata.json",
        {
            "id": f"{user}/{KERNEL}",
            "title": "Pokedex training",
            "code_file": "run.py",
            "language": "python",
            "kernel_type": "script",
            "is_private": True,
            "enable_gpu": True,
            "enable_internet": True,  # pesos de ImageNet y dependencias
            "machine_shape": "NvidiaTeslaT4",  # el PyTorch de Kaggle ya no admite la P100
            "dataset_sources": [f"{user}/{DATASET}"],
        },
    )
    return folder


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("action", choices=["data", "train", "status", "pull"])
    args, training_args = parser.parse_known_args()
    if training_args and args.action != "train":
        parser.error(f"argumentos desconocidos: {' '.join(training_args)}")

    user = username()
    if args.action == "data":
        push_data(user)
    elif args.action == "train":
        folder = write_kernel(user, ["--workers", "4", *training_args])
        kaggle("kernels", "push", "-p", str(folder), "--accelerator", "NvidiaTeslaT4")
    elif args.action == "status":
        kaggle("kernels", "status", f"{user}/{KERNEL}")
    else:
        # También baja el registro (.log) con el acierto de cada época.
        kaggle("kernels", "output", f"{user}/{KERNEL}", "-p", str(ROOT / "checkpoints"))


if __name__ == "__main__":
    main()
