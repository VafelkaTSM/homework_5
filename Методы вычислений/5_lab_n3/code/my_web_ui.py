"""Веб-интерфейс (Gradio) для инференса обученных моделей цифр.

Интерфейс соответствует torch.nn.Module из my_modules.py: модели принимают
одноканальные изображения (1, 1, 28, 28) и возвращают логиты 10 классов
(цифры 0-9, как в MNIST).

Модели ищутся в папке MODELS_DIR (по умолчанию trained_models рядом
с этим файлом). Имена файлов строятся от имени класса модели:
"{name}.pt" — веса, "{name}_params.json" — гиперпараметры (например,
MLPModel.pt и MLPModel_params.json, ViTModelBottleneck.pt и
ViTModelBottleneck_params.json). Поддерживаются два формата хранения:
    1. Полная модель: torch.save(model, "{name}.pt") — pickle всего nn.Module.
    2. Только веса: torch.save(model.state_dict(), "{name}.pt") — тогда рядом
       обязан лежать "{name}_params.json" вида
       {"class": "MLPModel", "params": {...гиперпараметры...}},
       где class — имя класса из my_modules.py, а params — гиперпараметры,
       достаточные для _build_model (как final_model_params.json
       из my_learning.py).

Вход модели нормализуется как EVAL_TRANSFORM в my_learning.py:
масштабирование в [0, 1] и Normalize(mean=0.1307, std=0.3081).
Модели обучены на MNIST: светлая цифра на тёмном фоне. Рисунок на холсте
(чёрная цифра на белом фоне) инвертируется всегда, загруженные картинки —
автоматически, если фон светлее цифры.
"""

import json
import math
import pickle
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import gradio as gr
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image

import my_modules

# Папка с обученными моделями (константа)
MODELS_DIR = Path(__file__).resolve().parent / "trained_models"
MODEL_EXTENSIONS = (".pt", ".pth")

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

_models_cache: dict[Path, torch.nn.Module] = {}


def list_models() -> list[str]:
    """Имена файлов моделей из MODELS_DIR."""
    if not MODELS_DIR.exists():
        return []
    return sorted(
        p.name
        for p in MODELS_DIR.iterdir()
        if p.is_file() and p.name.lower().endswith(MODEL_EXTENSIONS)
    )


def _load_checkpoint(path: Path):
    # Сначала безопасный режим (state_dict); полная модель требует pickle
    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except pickle.UnpicklingError, RuntimeError:
        return torch.load(path, map_location="cpu", weights_only=False)


def load_model(model_file: str) -> torch.nn.Module:
    """Загрузка модели из MODELS_DIR по имени файла (с кэшем)."""
    path = MODELS_DIR / model_file
    if path in _models_cache:
        return _models_cache[path]
    if not path.is_file():
        raise gr.Error(f"Файл модели не найден: {path}")

    checkpoint = _load_checkpoint(path)
    if isinstance(checkpoint, torch.nn.Module):
        model = checkpoint
    elif isinstance(checkpoint, dict):
        params_path = path.with_name(f"{path.stem}_params.json")
        if not params_path.is_file():
            raise gr.Error(
                f"Для весов {path.name} нужен файл {params_path.name} "
                "с полями 'class' и 'params'"
            )
        with open(params_path, encoding="utf-8") as f:
            info = json.load(f)
        model_cls = getattr(my_modules, info["class"])
        model = model_cls._build_model(info["params"], META)
        model.load_state_dict(checkpoint)
    else:
        raise gr.Error(f"Неизвестный формат модели: {path.name}")

    model.to(DEVICE).eval()
    _models_cache[path] = model
    return model


def preprocess_image(img: Image.Image, invert: bool = False) -> np.ndarray:
    """PIL -> одноканальный float32 массив 28x28 со значениями [0, 1]."""
    img = img.convert("L").resize((IMG_SIZE, IMG_SIZE), Image.Resampling.LANCZOS)
    arr = np.asarray(img, dtype=np.float32) / 255.0
    return 1.0 - arr if invert else arr


def mnist_invert_if_needed(arr: np.ndarray) -> tuple[np.ndarray, bool]:
    """Тёмная цифра на светлом фоне -> светлая цифра на тёмном (стиль MNIST).

    Эвристика: средняя яркость выше 0.5 означает преимущественно светлый
    (фоновый) фон — инвертируем. Возвращает (массив, был ли инвертирован).
    """
    if arr.mean() > 0.5:
        return 1.0 - arr, True
    return arr, False


def preview_image(arr: np.ndarray) -> Image.Image:
    """Увеличенный превью-кадр входа модели (28x28, пиксели без сглаживания)."""
    img = Image.fromarray(np.round(arr * 255).astype(np.uint8), mode="L")
    return img.resize((IMG_SIZE * 8, IMG_SIZE * 8), Image.Resampling.NEAREST)


def on_sketch(value) -> tuple[dict | None, Image.Image | None]:
    """Холст: последний нарисованный штрих становится текущим изображением."""
    if value is None or value.get("composite") is None:
        return None, None
    # MNIST: светлая цифра на тёмном фоне, холст рисует чёрным по белому
    arr = preprocess_image(value["composite"], invert=True)
    return {"image": arr, "source": "рисунок на холсте"}, preview_image(arr)


def on_upload(img: Image.Image | None):
    """Загрузка: картинка переводится в одноканальную, масштабируется до
    28x28 и при необходимости инвертируется под стиль MNIST."""
    if img is None:
        return gr.skip(), gr.skip()
    arr = preprocess_image(img)
    arr, inverted = mnist_invert_if_needed(arr)
    source = "загруженное изображение" + (" (инвертировано)" if inverted else "")
    return {"image": arr, "source": source}, preview_image(arr)


def run_inference(state: dict | None, model_file: str):
    """Инференс выбранной модели на последнем полученном изображении."""
    if not state or state.get("image") is None:
        raise gr.Error(
            "Нет изображения: нарисуйте цифру на холсте или загрузите картинку."
        )
    if not model_file:
        raise gr.Error("Выберите модель из списка.")

    model = load_model(model_file)
    arr = state["image"]  # (28, 28) float32 в [0, 1]
    x = torch.from_numpy(arr)[None, None].to(DEVICE)  # (1, 1, 28, 28)
    x = (x - NORMALIZE_MEAN) / NORMALIZE_STD

    with torch.no_grad():
        logits = model(x)
    probs = torch.softmax(logits.float(), dim=1)[0].cpu().numpy()
    pred = int(probs.argmax())

    fig, ax = plt.subplots(figsize=(6, 3.2))
    colors = ["#1f77b4"] * META["num_classes"]
    colors[pred] = "#d62728"
    ax.bar(range(META["num_classes"]), probs, color=colors)
    ax.set_xticks(range(META["num_classes"]))
    ax.set_xlabel("Цифра")
    ax.set_ylabel("Вероятность")
    ax.set_ylim(0, 1)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()

    top = math.floor(probs.max() * 1000) / 10
    result = (
        f"### Распознана цифра: **{pred}**\n\n"
        f"Уверенность: {top:.1f}%  \n"
        f"Источник изображения: {state['source']}  \n"
        f"Модель: `{model_file}`"
    )
    return fig, result


CSS = """
#preview img {
    image-rendering: pixelated;
}
"""


def build_app() -> gr.Blocks:
    """Сборка Gradio-интерфейса: холст/загрузка изображения, выбор модели,
    превью входа модели и диаграмма вероятностей по классам."""
    with gr.Blocks(title="Распознавание цифр") as demo:
        gr.Markdown(
            """
            # Распознавание рукописных цифр (MNIST)
            Нарисуйте цифру мышкой на холсте 28×28 или загрузите изображение
            (оно будет переведено в одноканальное, масштабировано до 28×28
            и приведено к стилю MNIST), затем выберите модель и нажмите
            «Запустить инференс».

            **Рекомендации к изображению:**
            - одна цифра по центру кадра, без лишних деталей и рамок;
            - лучше всего — светлая цифра на тёмном фоне, как в MNIST;
            - тёмная цифра на светлом фоне инвертируется автоматически;
            - при рисовании — штрихи средней толщины, без разрывов.
            """
        )

        state = gr.State()
        choices = list_models()

        with gr.Row():
            sketch = gr.Sketchpad(
                label="Холст 28×28 — нарисуйте цифру",
                image_mode="L",
                type="pil",
                canvas_size=(IMG_SIZE, IMG_SIZE),
                brush=gr.Brush(default_size=2, colors=["#000000"], color_mode="fixed"),
                height=280,
                elem_id="sketch",
            )
            upload = gr.Image(
                label="Или загрузите PNG",
                type="pil",
                image_mode="L",
                sources=["upload"],
                format="png",
                height=280,
            )

        with gr.Row():
            with gr.Column(scale=1):
                preview = gr.Image(
                    label="Вход модели (28×28)",
                    type="pil",
                    interactive=False,
                    height=280,
                    elem_id="preview",
                )
            with gr.Column(scale=1):
                model_dd = gr.Dropdown(
                    label="Модель",
                    choices=choices,
                    value=choices[0] if choices else None,
                    interactive=True,
                )
            with gr.Column(scale=1):
                refresh_btn = gr.Button("Обновить список моделей")
                run_btn = gr.Button("Запустить инференс", variant="primary")

        gr.Markdown("### Результат")
        with gr.Row():
            plot_out = gr.Plot(label="Распределение вероятностей по цифрам 0-9")
            result_out = gr.Markdown()

        sketch.change(fn=on_sketch, inputs=sketch, outputs=[state, preview])
        upload.change(fn=on_upload, inputs=upload, outputs=[state, preview])
        refresh_btn.click(
            fn=lambda: gr.Dropdown(
                choices=list_models(),
                value=(list_models() or [None])[0],
            ),
            outputs=model_dd,
        )
        run_btn.click(
            fn=run_inference,
            inputs=[state, model_dd],
            outputs=[plot_out, result_out],
        )

    return demo


if __name__ == "__main__":
    build_app().launch(css=CSS)
