"""Añade al dataset las fotos que dejas en data/my_images.

Uso: uv run python -m llm_pytorch.add_images

La primera vez crea una carpeta por especie (`025-pikachu`). Mete ahí las fotos tal
cual, con fondo y con cualquier nombre, y vuelve a lanzarlo. Una de cada cinco va al
examen en vez de al entrenamiento. Si borras una foto de my_images y lo relanzas,
también desaparece del dataset.
"""

import hashlib
from collections import Counter

import pandas as pd

from llm_pytorch.dataset import DATA_DIR, EXAM_DIR, EXTRA_DIR, load_labels
from llm_pytorch.image_io import open_rgba
from llm_pytorch.image_store import Seen, clean, fingerprint, is_badly_cut, save

MY_DIR = DATA_DIR / "my_images"
SUMMARY = DATA_DIR / "my_images_summary.csv"
EXAM_EVERY = 5


def main() -> None:
    labels = load_labels()
    folders = {
        row.id: MY_DIR / f"{row.id:03}-{row.name}"
        for row in labels[["id", "name"]].itertuples(index=False)
    }
    for folder in folders.values():
        folder.mkdir(parents=True, exist_ok=True)

    # El nombre sale del contenido: renombrar una foto no la duplica ni la cambia de grupo.
    sources = {}
    for pokemon_id, folder in folders.items():
        for path in sorted(
            p for p in folder.rglob("*") if p.is_file() and not p.name.startswith(".")
        ):
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            sources[pokemon_id, f"mine-{digest[:16]}"] = (path, int(digest, 16) % EXAM_EVERY == 0)

    for root in (EXTRA_DIR, EXAM_DIR):
        for path in root.glob("*/mine-*.webp"):
            if (int(path.parent.name), path.stem) not in sources:
                path.unlink()

    exam, train = Seen(), Seen()
    exam.add_folder(EXAM_DIR)
    train.add_folder(EXTRA_DIR)

    stats: Counter[str] = Counter()
    for (pokemon_id, name), (path, for_exam) in sources.items():
        root = EXAM_DIR if for_exam else EXTRA_DIR
        if (root / f"{pokemon_id:03}" / f"{name}.webp").is_file():
            stats["ya estaban"] += 1
            continue
        try:
            original = open_rgba(path)
            image = clean(original)
        except ValueError as error:
            problem = str(error)
        else:
            print_ = fingerprint(image)
            if is_badly_cut(original, image):
                problem = "al quitar el fondo casi no queda nada; prueba con otra foto"
            elif exam.has(pokemon_id, print_) or train.has(pokemon_id, print_):
                problem = "repetida"
            else:
                save(image, root, pokemon_id, name)
                (exam if for_exam else train).add(pokemon_id, print_)
                stats["nuevas para el examen" if for_exam else "nuevas para entrenar"] += 1
                continue
        stats["descartadas"] += 1
        print(f"  Descartada {path.relative_to(MY_DIR)}: {problem}")

    def count(root, pokemon_id: int, pattern: str) -> int:
        return len(list((root / f"{pokemon_id:03}").glob(pattern)))

    summary = pd.DataFrame(
        {
            "id": labels["id"],
            "name": labels["name"],
            "fotos_reales": [
                count(EXTRA_DIR, i, "real-*.webp") + count(EXTRA_DIR, i, "mine-*.webp")
                for i in labels["id"]
            ],
            "total_entrenamiento": [1 + count(EXTRA_DIR, i, "*.webp") for i in labels["id"]],
            "examen": [count(EXAM_DIR, i, "*.webp") for i in labels["id"]],
        }
    ).sort_values(["fotos_reales", "total_entrenamiento", "id"])
    summary.to_csv(SUMMARY, index=False)

    print(", ".join(f"{n} {what}" for what, n in stats.items()) or f"Mete fotos en {MY_DIR}")
    print(
        f"Especies sin ninguna foto real: {(summary['fotos_reales'] == 0).sum()} (lista en {SUMMARY})"
    )


if __name__ == "__main__":
    main()
