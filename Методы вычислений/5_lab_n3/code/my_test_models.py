"""Тест обученных моделей на собственном наборе PNG-изображений.

По умолчанию тестируются все три модели из my_modules.py (MLPModel,
CNNModel, ViTModel). Модель строится по гиперпараметрам из
logs/<ИмяМодели>/final_model_params.json и загружается с весами из
logs/<ИмяМодели>/final_model.pt (артефакты my_learning.py).

Каждое изображение data/my_images/<метка>_<вариант>.png переводится
в одноканальное 28x28, инвертируется (белый фон -> черный, стиль MNIST)
и нормализуется как EVAL_TRANSFORM в my_learning.py. Метка изображения —
первая цифра имени файла (до подчеркивания).

Результаты (предсказание по каждому файлу и итоговая точность модели)
выводятся в консоль и записываются в logs/test_my_images.log,
сводка метрик — в logs/my_images_test_summary.json.
"""

import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from my_modules import MLPModel, CNNModel, ViTModel, MLPModelBottleneck, CNNModelBottleneck, ViTModelBottleneck, _setup_logger

# Пути (константы)
LOG_ROOT = Path("logs")
IMAGES_DIR = Path("my_images")

# Тестируемые модели: класс из my_modules.py -> папка артефактов в logs/
MODELS = (MLPModel, CNNModel, ViTModel, MLPModelBottleneck, CNNModelBottleneck, ViTModelBottleneck)

# Размерности входа/выхода моделей (MNIST)
IMG_SIZE = 28
META = {
    "in_features": IMG_SIZE * IMG_SIZE,
    "img_size": IMG_SIZE,
    "in_channels": 1,
    "num_classes": 10,
}

# Нормализация, как в EVAL_TRANSFORM my_learning.py (статистики MNIST)
NORMALIZE_MEAN = 0.1307
NORMALIZE_STD = 0.3081

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

TEST_LOG_FILE = "test_my_images.log"
SUMMARY_FILE = "my_images_test_summary.json"


def true_label(image_path: Path) -> int:
    """Метка изображения — первая цифра имени файла (до подчеркивания)."""
    return int(image_path.stem.split("_")[0])


def load_image_tensor(image_path: Path) -> torch.Tensor:
    """PNG -> одноканальный тензор (1, 1, 28, 28): grayscale, инверсия, нормализация."""
    img = Image.open(image_path).convert("L")
    img = img.resize((IMG_SIZE, IMG_SIZE), Image.Resampling.LANCZOS)
    arr = np.asarray(img, dtype=np.float32) / 255.0
    arr = 1.0 - arr  # инверсия: белый фон -> черный, цифра светлая (стиль MNIST)
    x = torch.from_numpy(arr)[None, None]  # (1, 1, 28, 28)
    return (x - NORMALIZE_MEAN) / NORMALIZE_STD


def load_trained_model(model_cls) -> torch.nn.Module:
    """Модель из my_modules.py по артефактам my_learning.py в logs/<ИмяМодели>/."""
    model_dir = LOG_ROOT / model_cls.__name__
    with open(model_dir / "final_model_params.json", encoding="utf-8") as f:
        params = json.load(f)
    model = model_cls._build_model(params, META)
    state_dict = torch.load(
        model_dir / "final_model.pt", map_location=DEVICE, weights_only=True
    )
    model.load_state_dict(state_dict)
    return model.to(DEVICE).eval()


def test_model(
    model: torch.nn.Module,
    images: torch.Tensor,
    labels: torch.Tensor,
    image_paths: list[Path],
    logger,
) -> dict:
    """Инференс на всем наборе: лог по каждому файлу, метрики — в возврат."""
    with torch.no_grad():
        probs = torch.softmax(model(images).float(), dim=1)
    preds = probs.argmax(dim=1)

    for path, label, pred, prob in zip(image_paths, labels, preds, probs):
        logger.info(
            "  %s: метка=%d, предсказано=%d, уверенность=%.1f%%",
            path.name,
            label.item(),
            pred.item(),
            prob[pred] * 100,
        )

    correct = (preds == labels).sum().item()
    total = labels.size(0)
    accuracy = correct / total
    logger.info("  Итог: верно %d из %d, точность=%.4f", correct, total, accuracy)
    return {"accuracy": accuracy, "correct": correct, "total": total}


def main() -> None:
    logger = _setup_logger(__name__, LOG_ROOT, TEST_LOG_FILE, verbose=True)

    image_paths = sorted(IMAGES_DIR.glob("*.png"))
    if not image_paths:
        raise FileNotFoundError(f"В папке {IMAGES_DIR} не найдено PNG-изображений")

    images = torch.cat([load_image_tensor(p) for p in image_paths]).to(DEVICE)
    labels = torch.tensor([true_label(p) for p in image_paths], device=DEVICE)
    logger.info(
        "Набор %s: %d изображений, устройство=%s", IMAGES_DIR, len(image_paths), DEVICE
    )

    summary = {}
    for model_cls in MODELS:
        logger.info("=== %s ===", model_cls.__name__)
        model = load_trained_model(model_cls)
        summary[model_cls.__name__] = test_model(
            model, images, labels, image_paths, logger
        )

    summary_path = LOG_ROOT / SUMMARY_FILE
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    logger.info("Сводка сохранена в %s", summary_path)


if __name__ == "__main__":
    main()
