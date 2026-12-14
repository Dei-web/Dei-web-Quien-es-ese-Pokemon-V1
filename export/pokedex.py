"""Reconoce Pokémon sin PyTorch. Copia esta carpeta entera en tu API.

    from pokedex import predict
    predict(bytes_de_la_imagen)  # [{"name": "seedot", "probability": 0.99}, ...]

Dependencias: ver requirements.txt
"""

import json
import sys
from io import BytesIO
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image, ImageOps

HERE = Path(__file__).resolve().parent
NAMES = json.loads((HERE / "names.json").read_text())
CLASSIFIER = ort.InferenceSession(HERE / "pokemon.onnx", providers=["CPUExecutionProvider"])
SEGMENTER = ort.InferenceSession(HERE / "u2netp.onnx", providers=["CPUExecutionProvider"])

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def _run(session: ort.InferenceSession, pixels: np.ndarray) -> np.ndarray:
    """Normaliza una imagen [alto, ancho, 3] entre 0 y 1 y la pasa por el modelo."""
    batch = ((pixels - MEAN) / STD).transpose(2, 0, 1)[None].astype(np.float32)
    return session.run(None, {session.get_inputs()[0].name: batch})[0][0]


def _has_background(image: Image.Image) -> bool:
    pixels = np.asarray(image)
    if (pixels[..., 3] < 128).mean() > 0.01:
        return False
    rgb = pixels[..., :3]
    border = np.concatenate([rgb[0], rgb[-1], rgb[:, 0], rgb[:, -1]])
    return (border.min(axis=1) > 240).mean() < 0.9


def _remove_background(image: Image.Image) -> Image.Image:
    small = image.convert("RGB").resize((320, 320), Image.Resampling.LANCZOS)
    pixels = np.asarray(small, dtype=np.float32)
    mask = _run(SEGMENTER, pixels / max(pixels.max(), 1e-6))[0]
    mask = (mask - mask.min()) / max(mask.max() - mask.min(), 1e-6)
    alpha = Image.fromarray((mask * 255).astype(np.uint8))
    alpha = alpha.resize(image.size, Image.Resampling.LANCZOS)
    alpha = alpha.point(lambda a: a if a > 25 else 0)
    if alpha.getbbox() is None:
        return image
    result = image.copy()
    result.putalpha(alpha)
    return result


def _center_on_white(image: Image.Image) -> Image.Image:
    image = image.crop(image.getchannel("A").getbbox())
    side = round(max(image.size) * 1.05)
    canvas = Image.new("RGBA", (side, side), "white")
    canvas.alpha_composite(image, ((side - image.width) // 2, (side - image.height) // 2))
    return canvas.convert("RGB")


def predict(data: bytes, k: int = 3) -> list[dict]:
    """Devuelve los k nombres más probables. Lanza ValueError si no es una imagen."""
    try:
        with Image.open(BytesIO(data)) as opened:
            image = ImageOps.exif_transpose(opened).convert("RGBA")
    except (OSError, ValueError, SyntaxError, Image.DecompressionBombError) as error:
        raise ValueError("no es una imagen compatible o está dañada") from error

    if _has_background(image):
        image = _remove_background(image)
    image = _center_on_white(image).resize((224, 224), Image.Resampling.BILINEAR)
    scores = _run(CLASSIFIER, np.asarray(image, dtype=np.float32) / 255)

    probabilities = np.exp(scores - scores.max())
    probabilities /= probabilities.sum()
    top = probabilities.argsort()[::-1][:k]
    return [{"name": NAMES[i], "probability": round(float(probabilities[i]), 4)} for i in top]


if __name__ == "__main__":
    for path in sys.argv[1:]:
        print(path, predict(Path(path).read_bytes()))
