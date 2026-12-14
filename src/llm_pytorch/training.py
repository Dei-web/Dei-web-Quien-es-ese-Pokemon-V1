"""Entrena el clasificador de nombres de Pokémon.

Uso: uv run python -m llm_pytorch.training --output checkpoints/pokemon-v2.pt
"""

import argparse
import time
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader

from llm_pytorch.dataset import DATA_DIR, get_dataloaders
from llm_pytorch.model import build_model, save_checkpoint

CHECKPOINT = DATA_DIR.parent / "checkpoints" / "pokemon.pt"


def train_epoch(model, loader: DataLoader, criterion, optimizer, scheduler, device):
    model.train()
    total = 0.0
    for images, targets in loader:
        images, targets = images.to(device), targets.to(device)
        loss = criterion(model(images), targets)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        scheduler.step()
        total += loss.item() * len(images)
    return total / len(loader.sampler)


@torch.inference_mode()
def evaluate(model, loader: DataLoader, device) -> tuple[float, float]:
    """Devuelve el acierto top-1 y top-5."""
    model.eval()
    top1 = top5 = 0
    for images, targets in loader:
        top = model(images.to(device)).topk(5, dim=1).indices.cpu()
        hits = top == targets[:, None]
        top1 += hits[:, 0].sum().item()
        top5 += hits.sum().item()
    return top1 / len(loader.dataset), top5 / len(loader.dataset)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3, help="lr del cuerpo preentrenado")
    parser.add_argument("--head-lr", type=float, default=5e-3, help="lr del clasificador")
    parser.add_argument(
        "--per-species", type=int, default=12, help="imágenes de cada especie por época"
    )
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--output", type=Path, default=CHECKPOINT)
    args = parser.parse_args()

    torch.manual_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_loader, val_loader, exam_loader = get_dataloaders(
        args.batch_size, args.workers, args.per_species
    )
    names = train_loader.dataset.names
    model = build_model(len(names)).to(device)

    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    # El cuerpo ya sabe extraer rasgos; el clasificador empieza de cero y va más rápido.
    optimizer = torch.optim.AdamW(
        [
            {"params": model.features.parameters(), "lr": args.lr},
            {"params": model.classifier.parameters(), "lr": args.head_lr},
        ],
        weight_decay=0.01,
    )
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=[args.lr, args.head_lr],
        total_steps=args.epochs * len(train_loader),
        pct_start=0.2,
    )

    print(f"{len(names)} especies | {len(train_loader.dataset)} imágenes | dispositivo: {device}")
    for epoch in range(1, args.epochs + 1):
        start = time.perf_counter()
        loss = train_epoch(model, train_loader, criterion, optimizer, scheduler, device)
        val_top1, val_top5 = evaluate(model, val_loader, device)
        exam_top1, exam_top5 = evaluate(model, exam_loader, device)
        # Se guarda siempre la última época: elegir la mejor en validación
        # inflaría el resultado.
        save_checkpoint(args.output, model, names)
        print(
            f"Época {epoch:3d}/{args.epochs} | loss {loss:.3f} | "
            f"HOME {val_top1:.1%} (top-5 {val_top5:.1%}) | "
            f"fotos reales {exam_top1:.1%} (top-5 {exam_top5:.1%}) | {time.perf_counter() - start:.0f}s",
            flush=True,
        )
    print(f"Modelo guardado en {args.output}")


if __name__ == "__main__":
    main()
