"""Сравнение обученной PINN с аналитическим решением уравнения теплопроводности.

Условия задачи (из постановки):
    du/dt = d^2u/dx^2,             x in (0, 1), t in (0, 0.15],
    u(x, 0) = sin(pi * x),         x in [0, 1],
    du/dx(0, t) = du/dx(1, t) = 0, 0 < t <= 0.15.

Однородные краевые условия Неймана дают косинусный базис, поэтому точное
решение раскладывается в ряд Фурье по косинусам:
    u(x, t) = 2/pi + sum_{k=1..inf} [-4 / (pi * ((2k)^2 - 1))]
              * cos(2k * pi * x) * exp(-(2k * pi)^2 * t),   t > 0,
    u(x, 0) = sin(pi * x).

Скрипт строит 3D-график поверхностей аналитического решения и выхода PINN
в одних осях, а также графики среднего модуля разности и средней разности
(по x и по всей сетке). Итоговые метрики и графики сохраняются в директорию
OUTPUT_DIR (по умолчанию pinn_comparison рядом с этим файлом); обученная
модель берётся из MODELS_DIR (по умолчанию ./trained_models).
"""

import csv
import json
import pickle
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.patches import Patch

from my_modules import PINNModel

# --- Пути (константы) -------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "trained_models"  # по умолчанию "./trained_models"
MODEL_NAME = "PINNModel"  # файлы PINNModel.pt и PINNModel_params.json
OUTPUT_DIR = BASE_DIR / "pinn_comparison"  # куда пишутся графики и метрики

# --- Параметры задачи -------------------------------------------------------
X_MIN, X_MAX = 0.0, 1.0
T_MIN, T_MAX = 0.0, 0.15  # расчётная область; t = 0 добавлен для нач. условия
N_X = 201  # узлов по x
N_T = 151  # узлов по t
N_SERIES_TERMS = 2000  # число членов косинусного ряда (чётные n = 2..N)

# Архитектура по умолчанию (как в my_learning_PINN.py); если её нет в
# *_params.json, размеры слоёв восстанавливаются из state_dict.
IN_RANGES = [(0.0, 1.0), (0.0, 1.0)]
OUT_SIZE = 1
SEED = 42

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

FIGURE_SOLUTIONS = "analytic_vs_pinn.png"
FIGURE_METRICS = "error_metrics.png"
METRICS_JSON = "comparison_metrics.json"
PER_TIME_CSV = "per_time_metrics.csv"


def analytic_solution(
    x: np.ndarray | float,
    t: np.ndarray | float,
    n_terms: int = N_SERIES_TERMS,
) -> np.ndarray:
    """Аналитическое решение уравнения теплопроводности с условиями Неймана.

    x и t транслируются друг на друга (broadcast). При t = 0 возвращается
    начальное условие sin(pi * x): ряд Фурье в этой точке сходится к нему
    лишь в смысле L2 и даёт осцилляции Гиббса у границ.
    """
    x_arr, t_arr = np.broadcast_arrays(
        np.asarray(x, dtype=np.float64), np.asarray(t, dtype=np.float64)
    )
    u = np.full(x_arr.shape, 2.0 / np.pi, dtype=np.float64)
    # Ненулевые коэффициенты только у чётных n = 2k; нечётные равны нулю.
    for n in range(2, n_terms + 1, 2):
        coeff = -4.0 / (np.pi * (n * n - 1.0))
        decay = np.exp(-((n * np.pi) ** 2) * t_arr)
        u += coeff * np.cos(n * np.pi * x_arr) * decay
    return np.where(t_arr <= 0.0, np.sin(np.pi * x_arr), u)


def _load_checkpoint(path: Path):
    """Загрузка весов (state_dict) или полной модели (как в my_web_ui.py)."""
    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except pickle.UnpicklingError, RuntimeError:
        return torch.load(path, map_location="cpu", weights_only=False)


def load_pinn_model(model_name: str = MODEL_NAME) -> PINNModel:
    """Загрузка обученной PINN из MODELS_DIR.

    Поддерживаются оба формата: сохранённый state_dict вместе с
    {model_name}_params.json (гиперпараметры из my_learning_PINN.py) и полная
    сохранённая модель. Недостающие размеры архитектуры (n_layers,
    hidden_size) определяются по формам тензоров state_dict.
    """
    model_path = MODELS_DIR / f"{model_name}.pt"
    if not model_path.is_file():
        raise FileNotFoundError(f"Модель не найдена: {model_path}")

    checkpoint = _load_checkpoint(model_path)
    model: PINNModel
    if isinstance(checkpoint, PINNModel):
        model = checkpoint
    elif isinstance(checkpoint, dict):
        params_path = MODELS_DIR / f"{model_name}_params.json"
        if not params_path.is_file():
            raise FileNotFoundError(f"Не найден файл параметров: {params_path}")
        with open(params_path, encoding="utf-8") as f:
            info = json.load(f)
        params = info.get("params", info)
        activation = params.get("activation", params.get("activation_function"))
        if activation is None:
            raise ValueError(f"В {params_path.name} не указана функция активации")

        layer_indices = [
            int(key.split(".")[1])
            for key in checkpoint
            if key.startswith("layers.") and key.endswith(".weight")
        ]
        n_layers = params.get(
            "n_layers", (max(layer_indices) + 1) if layer_indices else 0
        )
        hidden_size = params.get("hidden_size", checkpoint["in_layer.weight"].shape[0])
        model = PINNModel._build_model(
            activation=activation,
            in_ranges=params.get("in_ranges", IN_RANGES),
            out_size=params.get("out_size", OUT_SIZE),
            n_layers=n_layers,
            hidden_size=hidden_size,
            seed=SEED,
            device=DEVICE,
        )
        model.load_state_dict(checkpoint)
    else:
        raise TypeError(f"Неизвестный формат модели: {model_path}")

    model.to(DEVICE)
    model.eval()
    return model


def predict_pinn(model: torch.nn.Module, x: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Выход PINN на сетке (t, x), возвращается массив формы (len(t), len(x))."""
    xx, tt = np.meshgrid(x, t)  # (n_t, n_x)
    points = torch.from_numpy(
        np.column_stack((xx.ravel(), tt.ravel())).astype(np.float32)
    ).to(DEVICE)
    with torch.no_grad():
        pred = model(points)
    return pred.cpu().numpy().reshape(xx.shape)


def plot_solutions(
    x: np.ndarray,
    t: np.ndarray,
    u_exact: np.ndarray,
    u_pinn: np.ndarray,
    metrics: dict,
    out_path: Path,
) -> None:
    """Один 3D-график: поверхности аналитического решения и выхода PINN."""
    # Прореживаем сетку для наглядности и скорости 3D-отрисовки.
    step_x = max(1, len(x) // 60)
    step_t = max(1, len(t) // 45)
    x_plot = x[::step_x]
    t_plot = t[::step_t]
    tt, xx = np.meshgrid(t_plot, x_plot, indexing="ij")
    exact_plot = u_exact[::step_t, ::step_x]
    pinn_plot = u_pinn[::step_t, ::step_x]

    exact_color = "#1f77b4"
    pinn_color = "#d62728"
    fig = plt.figure(figsize=(13, 9))
    ax = fig.add_subplot(111, projection="3d")
    ax.plot_surface(
        tt,
        xx,
        exact_plot,
        color=exact_color,
        alpha=0.70,
        linewidth=0,
        antialiased=True,
    )
    ax.plot_surface(
        tt,
        xx,
        pinn_plot,
        color=pinn_color,
        alpha=0.55,
        linewidth=0,
        antialiased=True,
    )
    ax.set_xlabel("t")
    ax.set_ylabel("x")
    ax.set_zlabel("u(x, t)")
    ax.set_title(
        "Аналитическое решение и выход PINN на одном 3D-графике",
        pad=20,
    )
    ax.view_init(elev=24, azim=-55)
    ax.legend(
        handles=[
            Patch(
                facecolor=exact_color,
                alpha=0.70,
                label="Аналитическое решение u(x, t)",
            ),
            Patch(facecolor=pinn_color, alpha=0.55, label="PINN u_PINN(x, t)"),
        ],
        loc="upper left",
    )
    fig.text(
        0.14,
        0.82,
        (
            f"Среднее |u_PINN - u_анал| = {metrics['mean_abs_diff']:.4e}\n"
            f"Средняя разность u_PINN - u_анал = {metrics['mean_diff']:.4e}"
        ),
        fontsize=10,
        bbox={"facecolor": "white", "alpha": 0.85, "edgecolor": "0.7"},
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_error_metrics(
    t: np.ndarray,
    per_time_abs: np.ndarray,
    per_time_mean: np.ndarray,
    metrics: dict,
    out_path: Path,
) -> None:
    """Графики MAE(t) и средней разности, а также итоговых метрик."""
    fig, (ax_time, ax_bar) = plt.subplots(1, 2, figsize=(14, 5))

    ax_time.plot(
        t,
        per_time_abs,
        label="среднее по x |u_PINN - u_анал|",
        color="#1f77b4",
    )
    ax_time.plot(
        t,
        per_time_mean,
        label="среднее по x (u_PINN - u_анал)",
        color="#d62728",
    )
    ax_time.axhline(0.0, color="0.5", linewidth=0.8, linestyle=":")
    ax_time.set_xlabel("t")
    ax_time.set_ylabel("Значение")
    ax_time.set_title("Средняя абсолютная разность и средняя разность")
    ax_time.grid(alpha=0.3)
    ax_time.legend(fontsize=9)

    names = ["Среднее |разности|", "Средняя разность", "Макс. |разность|"]
    values = [
        metrics["mean_abs_diff"],
        metrics["mean_diff"],
        metrics["max_abs_diff"],
    ]
    bar_colors = ["#1f77b4", "#d62728", "#2ca02c"]
    bars = ax_bar.bar(names, values, color=bar_colors)
    ax_bar.axhline(0.0, color="0.5", linewidth=0.8)
    ax_bar.set_ylabel("Значение")
    ax_bar.set_title("Итоговые метрики сравнения")
    ax_bar.grid(axis="y", alpha=0.3)
    for bar, value in zip(bars, values):
        va = "bottom" if value >= 0 else "top"
        offset = 0.02 * max(abs(v) for v in values + [1e-12])
        ax_bar.text(
            bar.get_x() + bar.get_width() / 2,
            value + (offset if value >= 0 else -offset),
            f"{value:.3e}",
            ha="center",
            va=va,
            fontsize=9,
        )
    ax_bar.margins(y=0.2)

    fig.suptitle(
        "Сравнение PINN с аналитическим решением: метрики разности", fontsize=13
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    """Расчёт, сравнение с аналитическим решением и сохранение результатов."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    x = np.linspace(X_MIN, X_MAX, N_X)
    t = np.linspace(T_MIN, T_MAX, N_T)
    xx, tt = np.meshgrid(x, t)  # (n_t, n_x)

    u_exact = analytic_solution(xx, tt)
    model = load_pinn_model(MODEL_NAME)
    u_pinn = predict_pinn(model, x, t)

    diff = u_pinn - u_exact
    per_time_abs = np.mean(np.abs(diff), axis=1)
    per_time_mean = np.mean(diff, axis=1)
    metrics = {
        "model": str(MODELS_DIR / f"{MODEL_NAME}.pt"),
        "domain": {
            "x": [X_MIN, X_MAX],
            "t": [T_MIN, T_MAX],
        },
        "grid": {"n_x": N_X, "n_t": N_T},
        "series_terms": N_SERIES_TERMS,
        "mean_abs_diff": float(np.mean(np.abs(diff))),
        "mean_diff": float(np.mean(diff)),
        "max_abs_diff": float(np.max(np.abs(diff))),
        "rmse": float(np.sqrt(np.mean(diff**2))),
        "relative_l2": float(
            np.linalg.norm(diff) / max(np.linalg.norm(u_exact), 1e-12)
        ),
        "u_exact_min": float(u_exact.min()),
        "u_exact_max": float(u_exact.max()),
        "u_pinn_min": float(u_pinn.min()),
        "u_pinn_max": float(u_pinn.max()),
    }

    solutions_path = OUTPUT_DIR / FIGURE_SOLUTIONS
    metrics_plot_path = OUTPUT_DIR / FIGURE_METRICS
    plot_solutions(x, t, u_exact, u_pinn, metrics, solutions_path)
    plot_error_metrics(t, per_time_abs, per_time_mean, metrics, metrics_plot_path)

    metrics_path = OUTPUT_DIR / METRICS_JSON
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)

    csv_path = OUTPUT_DIR / PER_TIME_CSV
    with open(csv_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["t", "mean_abs_diff", "mean_diff"])
        for time_value, abs_value, mean_value in zip(t, per_time_abs, per_time_mean):
            writer.writerow(
                [f"{time_value:.8g}", f"{abs_value:.8e}", f"{mean_value:.8e}"]
            )

    print(f"Модель: {MODELS_DIR / f'{MODEL_NAME}.pt'}")
    print(f"Среднее |u_PINN - u_анал|: {metrics['mean_abs_diff']:.6e}")
    print(f"Средняя разность u_PINN - u_анал: {metrics['mean_diff']:.6e}")
    print(f"Максимальная |разность|: {metrics['max_abs_diff']:.6e}")
    print(f"RMSE: {metrics['rmse']:.6e}")
    print(f"Графики и метрики сохранены в {OUTPUT_DIR}")
    print(f"  {solutions_path.name}, {metrics_plot_path.name}")
    print(f"  {metrics_path.name}, {csv_path.name}")


if __name__ == "__main__":
    main()
