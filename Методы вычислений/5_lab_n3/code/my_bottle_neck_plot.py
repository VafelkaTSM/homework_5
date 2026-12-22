"""2D-визуализация выходов get_bottleneck экспериментальных моделей MNIST.

Скрипт ищет модели в папке ./trained_models относительно директории запуска
(можно переопределить через --models-dir), прогоняет тестовый набор MNIST через
метод get_bottleneck каждого наследника с bottleneck-слоем и сохраняет для
каждой модели отдельный scatter-график: точки — 2D-координаты bottleneck,
цвет — метка цифры (0-9).

Поддерживаются те же форматы моделей, что и в my_web_ui.py.
Имена файлов строятся от имени класса модели: "{name}.pt" — веса,
"{name}_params.json" — гиперпараметры:
    1. Полная модель: torch.save(model, "{name}.pt") — pickle всего nn.Module.
    2. Только веса: torch.save(model.state_dict(), "{name}.pt") + файл
       "{name}_params.json" вида
       {"class": "MLPModelBottleneck", "params": {...гиперпараметры...}}.

По умолчанию графики сохраняются в ./bottleneck_plots/<имя_файла_модели>.png.
"""

import argparse
import json
import logging
import pickle
from pathlib import Path
from typing import Protocol, cast

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn
from torchvision import datasets

import my_modules
from my_modules import _setup_logger

# Пути по умолчанию (относительно директории запуска)
DEFAULT_MODELS_DIR = Path("trained_models")
DEFAULT_OUTPUT_DIR = Path("bottleneck_plots")
DEFAULT_DATA_DIR = Path("data")

# Размерности входа/выхода моделей (MNIST)
IMG_SIZE = 28
META = {
    "in_features": IMG_SIZE * IMG_SIZE,
    "img_size": IMG_SIZE,
    "in_channels": 1,
    "num_classes": 10,
}

# Нормализация MNIST (как EVAL_TRANSFORM в my_learning.py)
NORMALIZE_MEAN = 0.1307
NORMALIZE_STD = 0.3081

MODEL_EXTENSIONS = (".pt", ".pth")

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class BottleneckModel(Protocol):
    """Модель с методом get_bottleneck (для статической типизации Pylance)."""

    def get_bottleneck(self, x: torch.Tensor) -> torch.Tensor: ...


class BottleneckModelClass(Protocol):
    """Класс модели с фабричным методом _build_model."""

    @classmethod
    def _build_model(cls, params: dict, meta: dict) -> nn.Module: ...


def _load_checkpoint(path: Path):
    """Загрузка state_dict или полной модели (аналогично my_web_ui.py)."""
    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except pickle.UnpicklingError, RuntimeError:
        return torch.load(path, map_location="cpu", weights_only=False)


def load_bottleneck_model(path: Path, logger: logging.Logger) -> nn.Module | None:
    """Загрузка модели из .pt/.pth; None, если модель не поддерживает bottleneck."""
    try:
        checkpoint = _load_checkpoint(path)
    except Exception as error:  # noqa: BLE001 — битый файл не должен ронять весь скрипт
        logger.warning("Не удалось загрузить %s: %s", path, error)
        return None

    if isinstance(checkpoint, nn.Module):
        model = checkpoint
        if not callable(getattr(model, "get_bottleneck", None)):
            logger.warning(
                "%s пропущен: у класса %s нет метода get_bottleneck",
                path.name,
                type(model).__name__,
            )
            return None
        return model.eval()

    if isinstance(checkpoint, dict):
        params_path = path.with_name(f"{path.stem}_params.json")
        if not params_path.is_file():
            logger.warning(
                "%s пропущен: для весов нет файла %s",
                path.name,
                params_path.name,
            )
            return None

        with open(params_path, encoding="utf-8") as f:
            info = json.load(f)

        class_name = info.get("class")
        model_cls = (
            getattr(my_modules, class_name, None)
            if isinstance(class_name, str)
            else None
        )
        if not (
            isinstance(model_cls, type)
            and issubclass(model_cls, nn.Module)
            and callable(getattr(model_cls, "get_bottleneck", None))
        ):
            logger.warning(
                "%s пропущен: класс %s не является bottleneck-моделью",
                path.name,
                class_name,
            )
            return None

        model_cls = cast(BottleneckModelClass, model_cls)
        model = model_cls._build_model(info["params"], META)
        try:
            model.load_state_dict(checkpoint)
        except RuntimeError as error:
            logger.warning(
                "Не удалось загрузить веса %s в %s: %s",
                path.name,
                class_name,
                error,
            )
            return None
        return model.eval()

    logger.warning("%s пропущен: неизвестный формат файла", path.name)
    return None


def load_test_data(
    data_dir: Path, device: torch.device
) -> tuple[torch.Tensor, np.ndarray]:
    """Тестовый MNIST: картинки uint8 (N, 1, 28, 28) на device и метки numpy."""
    dataset = datasets.MNIST(root=str(data_dir), train=False, download=True)
    images = dataset.data.unsqueeze(1).to(device)
    labels = dataset.targets.cpu().numpy()
    return images, labels


def collect_bottleneck_coords(
    model: nn.Module,
    images: torch.Tensor,
    batch_size: int,
    device: torch.device,
) -> np.ndarray:
    """Выходы get_bottleneck для всех изображений: массив (N, 2)."""
    model = model.to(device).eval()
    bottleneck_model = cast(BottleneckModel, model)
    coords = []
    with torch.no_grad():
        for start in range(0, images.size(0), batch_size):
            batch = images[start : start + batch_size].to(dtype=torch.float32)
            batch = (batch / 255.0 - NORMALIZE_MEAN) / NORMALIZE_STD
            coords.append(bottleneck_model.get_bottleneck(batch).detach().cpu())
    return torch.cat(coords, dim=0).numpy()


def plot_bottleneck(
    coords: np.ndarray,
    labels: np.ndarray,
    model_name: str,
    out_path: Path,
) -> None:
    """Scatter-график 2D-выходов; у каждой метки свой цвет из tab10."""
    fig, ax = plt.subplots(figsize=(8, 6))
    cmap = plt.get_cmap("tab10")

    for label in np.unique(labels):
        mask = labels == label
        ax.scatter(
            coords[mask, 0],
            coords[mask, 1],
            s=8,
            alpha=0.65,
            color=cmap(int(label)),
            label=str(int(label)),
            linewidths=0,
        )

    ax.set_title(f"{model_name}: выход get_bottleneck на тесте MNIST")
    ax.set_xlabel("Компонента 1")
    ax.set_ylabel("Компонента 2")
    ax.grid(alpha=0.3)
    ax.legend(title="Цифра", markerscale=2, ncol=2, framealpha=0.9)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Построить 2D-графики выходов get_bottleneck для bottleneck-моделей "
            "из ./trained_models."
        )
    )
    parser.add_argument(
        "--models-dir",
        type=Path,
        default=DEFAULT_MODELS_DIR,
        help="Папка с моделями (.pt/.pth и *_params.json) (по умолчанию: ./trained_models)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Папка для графиков (по умолчанию: ./bottleneck_plots)",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=DEFAULT_DATA_DIR,
        help="Папка для датасета MNIST (по умолчанию: ./data)",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=1024,
        help="Размер батча при инференсе (по умолчанию: 1024)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    logger = _setup_logger(
        "my_bottle_neck_plot",
        args.output_dir,
        "bottleneck_plot.log",
        verbose=True,
    )

    if not args.models_dir.is_dir():
        logger.error("Папка с моделями не найдена: %s", args.models_dir)
        raise SystemExit(1)

    model_paths = sorted(
        path
        for path in args.models_dir.iterdir()
        if path.is_file() and path.suffix.lower() in MODEL_EXTENSIONS
    )
    if not model_paths:
        logger.error(
            "В папке %s нет файлов моделей %s", args.models_dir, MODEL_EXTENSIONS
        )
        raise SystemExit(1)

    images, labels = load_test_data(args.data_dir, DEVICE)
    logger.info("Тестовый MNIST: %d изображений, устройство=%s", images.size(0), DEVICE)

    plotted = 0
    for path in model_paths:
        model = load_bottleneck_model(path, logger)
        if model is None:
            continue

        coords = collect_bottleneck_coords(
            model, images, batch_size=args.batch_size, device=DEVICE
        )
        out_path = args.output_dir / f"{path.stem}.png"
        plot_bottleneck(coords, labels, type(model).__name__, out_path)
        logger.info(
            "%s: сохранён график %s (точек: %d)", path.name, out_path, coords.shape[0]
        )
        plotted += 1

    if plotted == 0:
        logger.error(
            "В %s не найдено ни одной bottleneck-модели с методом get_bottleneck",
            args.models_dir,
        )
        raise SystemExit(1)

    logger.info("Готово: построено графиков — %d", plotted)


if __name__ == "__main__":
    main()
