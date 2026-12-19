"""Обучение моделей MNIST: подбор гиперпараметров (Optuna, кросс-валидация)
и финальное обучение лучших конфигураций для MLPModel, CNNModel и ViTModel.

Результаты (логи, лучшие параметры, веса, метрики, графики лоссов)
сохраняются в папку logs/<ИмяМодели>/, сводка — в logs/summary.json.
"""

import json
import logging
import random
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn
from torchvision import datasets
from torchvision.transforms import v2

from my_modules import CNNModel, MLPModel, ViTModel

LOG_ROOT = Path("logs")
DATA_ROOT = Path("data")
TRAINED_MODELS_ROOT = Path("trained_models")

# True — подбирать гиперпараметры (Optuna, кросс-валидация);
# False — брать готовые гиперпараметры из TRAINED_MODELS_ROOT и сразу обучать финальные модели
RUN_HYPERPARAMETER_SEARCH = False

# Файлы с готовыми гиперпараметрами для каждой модели в TRAINED_MODELS_ROOT
PRETRAINED_PARAMS_FILES = {
    "MLPModel": "mlp_model_params.json",
    "CNNModel": "cnn_model_params.json",
    "ViTModel": "vit_model_params.json",
}

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)

MODELS = (MLPModel, CNNModel, ViTModel)

# Фиксация seed для воспроизводимости
SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)
random.seed(SEED)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Автотюнинг cuDNN под фиксированный размер входа
torch.backends.cudnn.benchmark = True

# Константы обучения
N_FOLDS = 6  # число фолдов кросс-валидации
MAX_EPOCHS = 50  # максимум эпох на одну модель
PATIENCE = 5  # ранняя остановка: эпох без улучшения val loss
WARMUP_EPOCHS = 3  # разогрев lr для AdamW
N_TRIALS = 50  # число итераций Optuna
MIN_DELTA = 1e-4  # минимальное улучшение val loss для сброса patience
EVAL_BATCH_SIZE = 1024  # размер батча при оценке (val/test)

# Параллелизм
N_PARALLEL_TRIALS = 1  # сколько итераций Optuna обучается одновременно (потоки)

CRITERION = nn.CrossEntropyLoss()

# Аугментации и нормализация выполняются на GPU батчами (transforms v2
# поддерживают батчевые CUDA-тензоры), CPU-конвейер с DataLoader не нужен
TRAIN_TRANSFORM = v2.Compose(
    [
        # Переводим в float32 и масштабируем значения из [0, 255] в [0.0, 1.0] (замена ToTensor)
        v2.ToDtype(torch.float32, scale=True),
        # Геометрические искажения: поворот ±15°, сдвиг до 10%, масштаб 90-110%
        v2.RandomAffine(degrees=(-15, 15), translate=(0.1, 0.1), scale=(0.9, 1.1)),
        # Небольшое перспективное искажение (имитация наклона листа) с вероятностью 30%
        v2.RandomPerspective(distortion_scale=0.2, p=0.3),
        # Случайное перекрытие части цифры (Cutout / Random Erasing)
        v2.RandomErasing(p=0.2, scale=(0.02, 0.12)),
        # Нормализация по среднему и стандартному отклонению MNIST
        v2.Normalize(mean=[0.1307], std=[0.3081]),
    ]
)

EVAL_TRANSFORM = v2.Compose(
    [
        v2.ToDtype(torch.float32, scale=True),
        v2.Normalize(mean=[0.1307], std=[0.3081]),
    ]
)


def plot_loss_curves(history: dict, model_name: str, out_path: Path) -> None:
    """График лоссов на обучающей и валидационной выборках, наложенных друг на друга."""
    fig, ax = plt.subplots(figsize=(8, 5))
    epochs = range(1, len(history["train_loss"]) + 1)
    ax.plot(epochs, history["train_loss"], marker="o", label="train loss")
    ax.plot(epochs, history["val_loss"], marker="o", label="val loss")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.set_title(f"{model_name}: train vs val loss")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def load_pretrained_hyperparameters(
    model_cls: type, params_dir: Path = TRAINED_MODELS_ROOT
) -> dict:
    """Загрузка готовых гиперпараметров модели из params_dir/<file>_params.json."""
    filename = PRETRAINED_PARAMS_FILES.get(model_cls.__name__)
    if filename is None:
        raise ValueError(
            f"Нет файла с гиперпараметрами для модели {model_cls.__name__}"
        )
    params_path = params_dir / filename
    with open(params_path, encoding="utf-8") as f:
        info = json.load(f)
    if info.get("class") != model_cls.__name__:
        raise ValueError(
            f"{params_path}: ожидается класс {model_cls.__name__}, "
            f"указан {info.get('class')!r}"
        )
    return dict(info["params"])


def main() -> None:
    """Для каждой модели: подбор (или загрузка готовых) гиперпараметров,
    финальное обучение, тестовые метрики и графики лоссов;
    сводка — в logs/summary.json."""
    LOG_ROOT.mkdir(parents=True, exist_ok=True)
    train_dataset = datasets.MNIST(root=DATA_ROOT, train=True, download=True)
    test_dataset = datasets.MNIST(root=DATA_ROOT, train=False, download=True)

    summary = {}
    for model_cls in MODELS:
        log_dir = LOG_ROOT / model_cls.__name__

        # Подбор гиперпараметров или загрузка готовых из trained_models
        if RUN_HYPERPARAMETER_SEARCH:
            logger.info("=== %s: hyperparameter search ===", model_cls.__name__)
            best_params = model_cls.find_hyperparameters(
                train_dataset,
                test_dataset,
                log_dir=log_dir,
                n_trials=N_TRIALS,
                max_epochs=MAX_EPOCHS,
                patience=PATIENCE,
                device=DEVICE,
                seed=SEED,
                n_folds=N_FOLDS,
                n_parallel_trials=N_PARALLEL_TRIALS,
                eval_batch_size=EVAL_BATCH_SIZE,
                warmup_epochs=WARMUP_EPOCHS,
                criterion=CRITERION,
                train_transform=TRAIN_TRANSFORM,
                eval_transform=EVAL_TRANSFORM,
                min_delta=MIN_DELTA,
            )
        else:
            logger.info(
                "=== %s: loading pretrained hyperparameters from %s ===",
                model_cls.__name__,
                TRAINED_MODELS_ROOT,
            )
            best_params = load_pretrained_hyperparameters(model_cls)
        logger.info("%s best hyperparameters: %s", model_cls.__name__, best_params)

        # Обучение финальной версии модели
        logger.info("=== %s: final training ===", model_cls.__name__)
        model_cls.train_final(
            train_dataset,
            test_dataset,
            hyperparameters=best_params,
            log_dir=log_dir,
            max_epochs=MAX_EPOCHS,
            patience=PATIENCE,
            device=DEVICE,
            seed=SEED,
            eval_batch_size=EVAL_BATCH_SIZE,
            warmup_epochs=WARMUP_EPOCHS,
            criterion=CRITERION,
            train_transform=TRAIN_TRANSFORM,
            eval_transform=EVAL_TRANSFORM,
            min_delta=MIN_DELTA,
        )

        # Результаты на тестовой выборке — из логов финального обучения
        with open(log_dir / "test_metrics.json", encoding="utf-8") as f:
            metrics = json.load(f)
        summary[model_cls.__name__] = metrics
        logger.info("%s test results: %s", model_cls.__name__, metrics)

        # Графики лоссов на train/val из логов финального обучения
        with open(log_dir / "history.json", encoding="utf-8") as f:
            history = json.load(f)
        plot_path = log_dir / "loss_curves.png"
        plot_loss_curves(history, model_cls.__name__, plot_path)
        logger.info("%s loss curves saved to %s", model_cls.__name__, plot_path)

    with open(LOG_ROOT / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    logger.info("=== Summary === %s", summary)


if __name__ == "__main__":
    main()
