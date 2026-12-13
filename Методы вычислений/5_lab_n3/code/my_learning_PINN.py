"""Обучение PINN для уравнения теплопроводности u_t = u_xx.

Условия уравнения (УрЧП, начальное и граничные) собираются здесь в список
PointCondition, а функция потерь — в объект Criterion1. Универсальная
PINNModel получает их готовыми, поэтому для другого уравнения достаточно
заменить критерий и генераторы точек.

Подбор функции активации (полный перебор) и финальное обучение лучшей
конфигурации. Используются два этапа оптимизации: Adam + ExponentialLR,
затем L-BFGS. Результат каждого запуска — лучший по валидации шаг.

Результаты (логи, лучшие параметры, веса, история и метрики) сохраняются
в папку logs/PINNModel/.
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

from my_modules import (
    Criterion1,
    PINNModel,
    PointCondition,
    add_fixed_coordinate,
    make_grid_generator,
    make_sobol_generator,
)

LOG_ROOT = Path("logs")

# Фиксация seed для воспроизводимости
SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)
random.seed(SEED)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)

# Константы инициализации модели.
# Линейная часть: 2 -> 32 -> 32 -> 32 -> 32 -> 32 -> 1
IN_RANGES = [(0.0, 1.0), (0.0, 1.0)]  # диапазоны по x и по t
OUT_SIZE = 1
N_LAYERS = 4  # число внутренних слоёв hidden_size -> hidden_size
HIDDEN_SIZE = 32

# Бюджеты обучения
N_PDE = 10000  # точек УрЧП на шаг
N_BOUNDARY = 1000  # точек на каждое условие (x,0), (0,t), (1,t)
N_VAL_PDE = 5000  # точек УрЧП для валидации
N_VAL_BOUNDARY = 500  # точек на каждое условие для валидации
MAX_ADAM_STEPS = 25000
MAX_LBFGS_STEPS = 6000
EVAL_EVERY = 100  # шагов между проверками валидации
ADAM_PATIENCE = 2000  # шагов без улучшения val_loss до перехода на L-BFGS
MIN_DELTA = 1e-6
ADAM_LR = 1e-3
ADAM_GAMMA = 0.9999
LBFGS_LR = 1.0
LBFGS_HISTORY_SIZE = 50


def make_line_condition(axis: int, value: float, seed: int) -> PointCondition:
    """Условие на линии axis = value: начальный момент или граница."""
    return PointCondition(
        train=add_fixed_coordinate(make_sobol_generator(1, seed), axis, value),
        validation=add_fixed_coordinate(make_grid_generator(1), axis, value),
        n_train=N_BOUNDARY,
        n_validation=N_VAL_BOUNDARY,
    )


def make_conditions(seed: int = SEED) -> list[PointCondition]:
    """Создаёт условия уравнения теплопроводности u_t = u_xx.

    Порядок условий совпадает с порядком невязок в Criterion1:
    УрЧП (x, t), начальное условие (x, 0), границы (0, t) и (1, t).
    Точки обучения — последовательности Соболя (равномерное покрытие),
    точки валидации — равномерная сетка с одинаковым интервалом.
    """
    return [
        PointCondition(
            train=make_sobol_generator(2, seed),
            validation=make_grid_generator(2),
            n_train=N_PDE,
            n_validation=N_VAL_PDE,
        ),
        make_line_condition(axis=1, value=0.0, seed=seed + 1),  # (x, 0)
        make_line_condition(axis=0, value=0.0, seed=seed + 2),  # (0, t)
        make_line_condition(axis=0, value=1.0, seed=seed + 3),  # (1, t)
    ]


def plot_loss_curves(history: dict, out_path: Path) -> None:
    """График train/val лосса по шагам обучения."""
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(history["step"], history["train_loss"], label="train loss")
    ax.plot(history["step"], history["val_loss"], label="val loss")
    ax.set_xlabel("Step")
    ax.set_ylabel("Loss")
    ax.set_yscale("log")
    ax.set_title("PINN: train vs val loss")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    """Подбор активации, финальное обучение и сохранение артефактов."""
    LOG_ROOT.mkdir(parents=True, exist_ok=True)
    log_dir = LOG_ROOT / PINNModel.__name__
    criterion = Criterion1()
    conditions = make_conditions(SEED)

    train_kwargs = {
        "in_ranges": IN_RANGES,
        "out_size": OUT_SIZE,
        "n_layers": N_LAYERS,
        "hidden_size": HIDDEN_SIZE,
        "device": DEVICE,
        "seed": SEED,
        "max_adam_steps": MAX_ADAM_STEPS,
        "max_lbfgs_steps": MAX_LBFGS_STEPS,
        "eval_every": EVAL_EVERY,
        "adam_patience": ADAM_PATIENCE,
        "min_delta": MIN_DELTA,
        "adam_lr": ADAM_LR,
        "adam_gamma": ADAM_GAMMA,
        "lbfgs_lr": LBFGS_LR,
        "lbfgs_history_size": LBFGS_HISTORY_SIZE,
    }

    logger.info("=== %s: hyperparameter search ===", PINNModel.__name__)
    best_params = PINNModel.find_hyperparameters(
        criterion,
        conditions,
        log_dir=log_dir,
        verbose=True,
        **train_kwargs,
    )
    logger.info("%s best hyperparameters: %s", PINNModel.__name__, best_params)

    logger.info("=== %s: final training ===", PINNModel.__name__)
    PINNModel.train_final(
        criterion,
        conditions,
        hyperparameters=best_params,
        log_dir=log_dir,
        verbose=True,
        **train_kwargs,
    )

    # Итоговые метрики финальной модели
    with open(log_dir / "metrics.json", encoding="utf-8") as f:
        metrics = json.load(f)
    logger.info("%s validation results: %s", PINNModel.__name__, metrics)

    # Графики лоссов из истории финального обучения
    with open(log_dir / "history.json", encoding="utf-8") as f:
        history = json.load(f)
    plot_path = log_dir / "loss_curves.png"
    plot_loss_curves(history, plot_path)
    logger.info("Loss curves saved to %s", plot_path)


if __name__ == "__main__":
    main()
