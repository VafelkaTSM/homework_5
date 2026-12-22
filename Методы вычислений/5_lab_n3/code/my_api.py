"""Простой FastAPI-сервис для инференса обученных моделей цифр.

Модели ищутся в папке ``trained_models`` относительно директории запуска
(по умолчанию ``.\\trained_models``). Имена файлов строятся от имени класса
модели: ``{name}.pt`` — веса, ``{name}_params.json`` — гиперпараметры
(например, ``MLPModel.pt`` и ``MLPModel_params.json``). Поддерживаются те же
два формата, что и в ``my_web_ui.py``:

    1. Полная модель: ``torch.save(model, "{name}.pt")``.
    2. Только веса: ``torch.save(model.state_dict(), "{name}.pt")`` + рядом
       ``"{name}_params.json"`` с полями ``class`` и ``params``.

Изображение переводится в одноканальное, масштабируется до 28x28 и
инвертируется, если фон белый (средняя яркость > 0.5). Вход нормализуется
так же, как при обучении: ``(x - 0.1307) / 0.3081``.

Запуск:
    uvicorn my_api:app --reload
    # или
    python my_api.py

Пример запроса:
    curl -X POST http://127.0.0.1:8000/predict ^
         -F "model=MLPModel.pt" ^
         -F "image=@my_images/3_1.png"
"""

import io
import json
import pickle
from pathlib import Path
from typing import Annotated

import numpy as np
import torch
import uvicorn
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel

import my_modules

# Папка с обученными моделями относительно директории запуска
MODELS_DIR = Path("trained_models")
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

app = FastAPI(
    title="Распознавание рукописных цифр (MNIST)",
    description="Инференс моделей MLP/CNN/ViT, обученных на MNIST.",
)

_models_cache: dict[Path, torch.nn.Module] = {}


class PredictResponse(BaseModel):
    model: str
    prediction: int
    probabilities: list[float]
    inverted: bool


def list_models() -> list[str]:
    """Имена файлов моделей из MODELS_DIR."""
    if not MODELS_DIR.exists():
        return []
    return sorted(
        p.name
        for p in MODELS_DIR.iterdir()
        if p.is_file() and p.name.lower().endswith(MODEL_EXTENSIONS)
    )


def _resolve_model_path(model_file: str) -> Path:
    """Путь к модели внутри MODELS_DIR с защитой от выхода из папки."""
    base = MODELS_DIR.resolve()
    path = (base / model_file).resolve()
    if not path.is_relative_to(base) or path == base:
        raise HTTPException(status_code=400, detail="Некорректное имя модели")
    if not path.is_file():
        raise HTTPException(
            status_code=404,
            detail=f"Файл модели не найден: {path.name}. "
            f"Доступные модели: {list_models()}",
        )
    return path


def _load_checkpoint(path: Path):
    # Сначала безопасный режим (state_dict); полная модель требует pickle
    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except pickle.UnpicklingError, RuntimeError:
        return torch.load(path, map_location="cpu", weights_only=False)


def load_model(model_file: str) -> tuple[str, torch.nn.Module]:
    """Загрузка модели из MODELS_DIR по имени файла (с кэшем)."""
    path = _resolve_model_path(model_file)
    if path in _models_cache:
        return path.name, _models_cache[path]

    try:
        checkpoint = _load_checkpoint(path)
        if isinstance(checkpoint, torch.nn.Module):
            model = checkpoint
        elif isinstance(checkpoint, dict):
            params_path = path.with_name(f"{path.stem}_params.json")
            if not params_path.is_file():
                raise HTTPException(
                    status_code=400,
                    detail=f"Для весов {path.name} нужен файл "
                    f"{params_path.name} с полями 'class' и 'params'",
                )
            with open(params_path, encoding="utf-8") as f:
                info = json.load(f)
            model_cls = getattr(my_modules, info["class"])
            model = model_cls._build_model(info["params"], META)
            model.load_state_dict(checkpoint)
        else:
            raise HTTPException(
                status_code=400,
                detail=f"Неизвестный формат модели: {path.name}",
            )
    except HTTPException:
        raise
    except (KeyError, AttributeError, json.JSONDecodeError, RuntimeError) as exc:
        raise HTTPException(
            status_code=400,
            detail=f"Не удалось загрузить модель {path.name}: {exc}",
        ) from exc

    model.to(DEVICE).eval()
    _models_cache[path] = model
    return path.name, model


def preprocess_image(img: Image.Image) -> np.ndarray:
    """PIL -> одноканальный float32 массив 28x28 со значениями [0, 1]."""
    img = img.convert("L").resize((IMG_SIZE, IMG_SIZE), Image.Resampling.LANCZOS)
    return np.asarray(img, dtype=np.float32) / 255.0


def mnist_invert_if_needed(arr: np.ndarray) -> tuple[np.ndarray, bool]:
    """Тёмная цифра на светлом фоне -> светлая цифра на тёмном (стиль MNIST).

    Эвристика: средняя яркость выше 0.5 означает преимущественно светлый
    (фоновый) фон — инвертируем. Возвращает (массив, был ли инвертирован).
    """
    if arr.mean() > 0.5:
        return 1.0 - arr, True
    return arr, False


@app.get("/models", response_model=list[str])
def get_models() -> list[str]:
    """Список доступных файлов моделей."""
    return list_models()


@app.post("/predict", response_model=PredictResponse)
async def predict(
    model: Annotated[str, Form(description="Имя файла модели из trained_models")],
    image: Annotated[UploadFile, File(description="Изображение с цифрой")],
) -> PredictResponse:
    """Инференс выбранной модели по загруженному изображению."""
    model_name, net = load_model(model)

    try:
        img = Image.open(io.BytesIO(await image.read()))
        img.load()
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise HTTPException(
            status_code=400,
            detail=f"Не удалось прочитать изображение: {exc}",
        ) from exc

    arr = preprocess_image(img)
    arr, inverted = mnist_invert_if_needed(arr)

    x = torch.from_numpy(arr)[None, None].to(DEVICE)  # (1, 1, 28, 28)
    x = (x - NORMALIZE_MEAN) / NORMALIZE_STD

    with torch.inference_mode():
        logits = net(x)
    probs = torch.softmax(logits.float(), dim=1)[0].cpu().numpy()
    pred = int(probs.argmax())

    return PredictResponse(
        model=model_name,
        prediction=pred,
        probabilities=[float(p) for p in probs],
        inverted=inverted,
    )


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000)
