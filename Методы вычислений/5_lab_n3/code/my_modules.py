import copy
import json
import logging
import random
from collections.abc import Callable, Generator
from pathlib import Path
from typing import ClassVar, Literal, Protocol, cast

import numpy as np
import optuna
import torch
from torch import nn, optim
from torch.utils.data import DataLoader, TensorDataset

EPS = 1e-8

class TensorClassificationDataset(Protocol):
    """Датасет с тензорными картинками и метками, как torchvision MNIST."""

    data: torch.Tensor
    targets: torch.Tensor


def get_activation(
    activation_function: Literal["ReLU", "SiLU", "GELU"],
) -> nn.ReLU | nn.SiLU | nn.GELU:
    """Слой активации по его имени (для сэмплирования из Optuna)."""
    match activation_function:
        case "ReLU":
            return nn.ReLU()
        case "SiLU":
            return nn.SiLU()
        case "GELU":
            return nn.GELU()
        case _:
            raise ValueError(f"Unknown activation function: {activation_function}")


def k_fold_generator(
    n_samples: int, k: int, seed: int, shuffle: bool = True
) -> Generator[tuple[list[int], list[int]]]:
    """Генератор K фолдов: на каждом шаге отдаёт (индексы train, индексы val).

    Разбиение детерминировано при фиксированном seed; остаток от деления
    n_samples на k распределяется по первым фолдам.
    """
    indices = list(range(n_samples))

    if shuffle:
        rng = random.Random(seed)
        rng.shuffle(indices)

    fold_sizes = [n_samples // k] * k
    for i in range(n_samples % k):
        fold_sizes[i] += 1

    current = 0
    for fold_size in fold_sizes:
        start, stop = current, current + fold_size

        val_idx = indices[start:stop]
        train_idx = indices[:start] + indices[stop:]

        yield train_idx, val_idx
        current = stop


def layer_sizes(n_layers: int, a: int) -> list[int]:
    """Массив размеров длины n_layers + 1: [2^a, 2^(a-1), ..., 2^(a-n)]."""
    return [2 ** (a - i) for i in range(n_layers + 1)]


def to_gpu_tensors(
    dataset: TensorClassificationDataset, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    """MNIST целиком в видеопамять: картинки (N, 1, 28, 28) uint8 и метки (N,)."""
    images = dataset.data.unsqueeze(1).to(device)
    labels = dataset.targets.to(device)
    return images, labels


def dataset_meta(images: torch.Tensor, labels: torch.Tensor) -> dict:
    """Размерности входа/выхода модели, выведенные из данных."""
    return {
        "in_features": images[0].numel(),
        "img_size": images.shape[-1],
        "in_channels": images.shape[1],
        "num_classes": int(labels.max().item()) + 1,
    }


def make_loader(
    images: torch.Tensor,
    labels: torch.Tensor,
    batch_size: int,
    shuffle: bool,
    drop_last: bool = False,
) -> DataLoader:
    """DataLoader поверх CUDA-тензоров: батчи нарезаются прямо в видеопамяти.

    Воркеры и pin_memory не нужны — данные уже на GPU, num_workers=0.
    drop_last=True: BatchNorm1d падает на батче из одного объекта.
    """
    return DataLoader(
        TensorDataset(images, labels),
        batch_size=batch_size,
        shuffle=shuffle,
        drop_last=drop_last,
        num_workers=0,
    )


def evaluate_loss(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    eval_transform: Callable[[torch.Tensor], torch.Tensor],
) -> float:
    """Средний лосс модели на выборке (взвешенный по размеру батчей)."""
    model.eval()
    loss_sum, n_samples = 0.0, 0
    with torch.no_grad():
        for batch_x, batch_y in loader:
            out = model(eval_transform(batch_x))
            loss_sum += criterion(out, batch_y).item() * batch_y.size(0)
            n_samples += batch_y.size(0)
    return loss_sum / n_samples


def evaluate_accuracy(
    model: nn.Module,
    loader: DataLoader,
    eval_transform: Callable[[torch.Tensor], torch.Tensor],
) -> float:
    """Доля верных предсказаний (argmax логитов) на выборке."""
    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for batch_x, batch_y in loader:
            preds = model(eval_transform(batch_x)).argmax(dim=1)
            correct += (preds == batch_y).sum().item()
            total += batch_y.size(0)
    return correct / total


def make_optimizer(
    model: nn.Module,
    optimizer_name: str,
    lr: float,
    warmup_epochs: int,
    weight_decay: float = 0.0,
) -> tuple[optim.Optimizer, optim.lr_scheduler.LRScheduler | None]:
    if optimizer_name == "AdamW_warmup":
        optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
        # Линейный разогрев lr в первые warmup_epochs эпох
        scheduler = optim.lr_scheduler.LambdaLR(
            optimizer, lambda epoch: min(1.0, (epoch + 1) / warmup_epochs)
        )
    elif optimizer_name == "SGD_nesterov":
        optimizer = optim.SGD(model.parameters(), lr=lr, momentum=0.9, nesterov=True)
        scheduler = None
    else:
        raise ValueError(f"Unknown optimizer: {optimizer_name}")
    return optimizer, scheduler


def build_optimizer(
    model: nn.Module, params: dict, warmup_epochs: int
) -> tuple[optim.Optimizer, optim.lr_scheduler.LRScheduler | None]:
    """Оптимизатор и (опционально) планировщик lr по подобранным параметрам."""
    if params["optimizer"] == "AdamW_warmup":
        return make_optimizer(
            model,
            "AdamW_warmup",
            params["adamw_lr"],
            warmup_epochs,
            params["adamw_weight_decay"],
        )
    return make_optimizer(model, "SGD_nesterov", params["sgd_lr"], warmup_epochs)


def train_one_model(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    optimizer: optim.Optimizer,
    scheduler: optim.lr_scheduler.LRScheduler | None,
    max_epochs: int,
    patience: int,
    criterion: nn.Module,
    train_transform: Callable[[torch.Tensor], torch.Tensor],
    eval_transform: Callable[[torch.Tensor], torch.Tensor],
    min_delta: float,
) -> dict:
    """Обучение с ранней остановкой по лоссу на валидационной выборке.

    Возвращает веса лучшей эпохи, лоссы на ней и историю обучения.
    """
    best_val_loss = float("inf")
    best_train_loss = float("inf")
    best_state = None
    epochs_without_improvement = 0
    history = {"train_loss": [], "val_loss": []}

    for epoch in range(max_epochs):
        model.train()
        train_loss_sum, n_train = 0.0, 0
        for batch_x, batch_y in train_loader:
            batch_x = train_transform(batch_x)
            optimizer.zero_grad()
            out = model(batch_x)
            loss = criterion(out, batch_y)
            loss.backward()
            optimizer.step()
            train_loss_sum += loss.item() * batch_y.size(0)
            n_train += batch_y.size(0)
        train_loss = train_loss_sum / n_train

        val_loss = evaluate_loss(model, val_loader, criterion, eval_transform)
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)

        if scheduler is not None:
            scheduler.step()

        if val_loss < best_val_loss - min_delta:
            best_val_loss = val_loss
            best_train_loss = train_loss
            best_state = copy.deepcopy(model.state_dict())
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)

    return {
        "best_train_loss": best_train_loss,
        "best_val_loss": best_val_loss,
        "history": history,
        "stopped_epoch": len(history["train_loss"]),
    }


def _setup_logger(
    name: str, log_dir: str | Path, filename: str, verbose: bool
) -> logging.Logger:
    """Логгер с записью в файл log_dir/filename и, при verbose=True, в терминал."""
    log_path = Path(log_dir)
    log_path.mkdir(parents=True, exist_ok=True)

    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    logger.propagate = False
    logger.handlers.clear()  # при повторных вызовах не плодить хендлеры

    formatter = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s")
    file_handler = logging.FileHandler(log_path / filename, encoding="utf-8")
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)
    if verbose:
        stream_handler = logging.StreamHandler()
        stream_handler.setFormatter(formatter)
        logger.addHandler(stream_handler)
    return logger


class SearchableModelMixin:
    """Подбор гиперпараметров (Optuna, кросс-валидация) и финальное обучение.

    Класс модели задаёт DEFAULT_PARAM_RANGES, _sample_params и _build_model;
    общий конвейер (фолды, ранняя остановка, логирование, артефакты) — здесь.
    """

    DEFAULT_PARAM_RANGES: ClassVar[dict] = {}

    @classmethod
    def _sample_params(cls, trial: optuna.Trial, param_ranges: dict) -> dict:
        raise NotImplementedError

    @classmethod
    def _build_model(cls, params: dict, meta: dict) -> nn.Module:
        raise NotImplementedError

    @classmethod
    def _trial_user_attrs(cls, params: dict) -> dict:
        """Дополнительные атрибуты итерации Optuna (архитектура и т.п.)."""
        return {}

    @classmethod
    def _objective(
        cls,
        trial: optuna.Trial,
        train_images: torch.Tensor,
        train_labels: torch.Tensor,
        test_images: torch.Tensor | None,
        test_labels: torch.Tensor | None,
        param_ranges: dict,
        meta: dict,
        max_epochs: int,
        patience: int,
        logger: logging.Logger,
        *,
        device: torch.device,
        seed: int,
        n_folds: int,
        eval_batch_size: int,
        warmup_epochs: int,
        criterion: nn.Module,
        train_transform: Callable[[torch.Tensor], torch.Tensor],
        eval_transform: Callable[[torch.Tensor], torch.Tensor],
        min_delta: float,
    ) -> float:
        params = cls._sample_params(trial, param_ranges)

        test_loader = (
            make_loader(
                test_images, test_labels, batch_size=eval_batch_size, shuffle=False
            )
            if test_images is not None and test_labels is not None
            else None
        )

        fold_train_losses, fold_val_losses, fold_test_losses = [], [], []

        for fold, (train_idx, val_idx) in enumerate(
            k_fold_generator(train_images.size(0), n_folds, seed)
        ):
            train_loader = make_loader(
                train_images[train_idx],
                train_labels[train_idx],
                batch_size=params["batch_size"],
                shuffle=True,
                drop_last=True,
            )
            val_loader = make_loader(
                train_images[val_idx],
                train_labels[val_idx],
                batch_size=eval_batch_size,
                shuffle=False,
            )

            # Модель и оптимизатор инициализируются заново для каждого фолда
            fold_model = cls._build_model(params, meta).to(device)
            fold_optimizer, fold_scheduler = build_optimizer(
                fold_model, params, warmup_epochs
            )

            result = train_one_model(
                fold_model,
                train_loader,
                val_loader,
                fold_optimizer,
                fold_scheduler,
                max_epochs=max_epochs,
                patience=patience,
                criterion=criterion,
                train_transform=train_transform,
                eval_transform=eval_transform,
                min_delta=min_delta,
            )

            fold_train_losses.append(result["best_train_loss"])
            fold_val_losses.append(result["best_val_loss"])

            # Лосс на тесте логируется, но НЕ участвует в отборе гиперпараметров
            if test_loader is not None:
                test_loss = evaluate_loss(
                    fold_model, test_loader, criterion, eval_transform
                )
                fold_test_losses.append(test_loss)
                logger.info(
                    "Trial %d fold %d/%d: train_loss=%.4f val_loss=%.4f test_loss=%.4f (epochs=%d)",
                    trial.number,
                    fold + 1,
                    n_folds,
                    result["best_train_loss"],
                    result["best_val_loss"],
                    test_loss,
                    result["stopped_epoch"],
                )
            else:
                logger.info(
                    "Trial %d fold %d/%d: train_loss=%.4f val_loss=%.4f (epochs=%d)",
                    trial.number,
                    fold + 1,
                    n_folds,
                    result["best_train_loss"],
                    result["best_val_loss"],
                    result["stopped_epoch"],
                )

            # Отсечение (pruning) неудачных испытаний по мере прохождения фолдов
            trial.report(float(np.mean(fold_val_losses, keepdims=False)), step=fold)
            if trial.should_prune():
                raise optuna.exceptions.TrialPruned()

        # Логирование итерации: гиперпараметры и лоссы по фолдам
        for attr_name, attr_value in cls._trial_user_attrs(params).items():
            trial.set_user_attr(attr_name, attr_value)
        trial.set_user_attr("fold_train_losses", fold_train_losses)
        trial.set_user_attr("fold_val_losses", fold_val_losses)
        trial.set_user_attr("mean_train_loss", float(np.mean(fold_train_losses, keepdims=False)))
        if fold_test_losses:
            trial.set_user_attr("fold_test_losses", fold_test_losses)
            trial.set_user_attr("mean_test_loss", float(np.mean(fold_test_losses, keepdims=False)))

        mean_test = (
            f" mean_test_loss={np.mean(fold_test_losses, keepdims=False):.4f}"
            if fold_test_losses
            else ""
        )
        logger.info(
            "Trial %d finished: params=%s | mean_train_loss=%.4f mean_val_loss=%.4f%s",
            trial.number,
            trial.params,
            np.mean(fold_train_losses, keepdims=False),
            np.mean(fold_val_losses, keepdims=False),
            mean_test,
        )

        # Целевая метрика — средний лосс на валидационных фолдах (тест не используется)
        return float(np.mean(fold_val_losses, keepdims=False))

    @classmethod
    def _log_best_trial(cls, study: optuna.Study, logger: logging.Logger) -> None:
        trial = study.best_trial
        logger.info("=== Best trial #%d ===", trial.number)
        logger.info("Hyperparameters: %s", trial.params)
        for attr_name, attr_value in trial.user_attrs.items():
            logger.info("%s: %s", attr_name, attr_value)
        logger.info("Mean val loss: %.4f", trial.value)

    @classmethod
    def find_hyperparameters(
        cls,
        train_dataset: TensorClassificationDataset,
        test_dataset: TensorClassificationDataset | None = None,
        param_ranges: dict | None = None,
        *,
        log_dir: str | Path,
        best_params: dict | None = None,
        verbose: bool = True,
        n_trials: int,
        max_epochs: int,
        patience: int,
        device: torch.device,
        seed: int,
        n_folds: int,
        n_parallel_trials: int,
        eval_batch_size: int,
        warmup_epochs: int,
        criterion: nn.Module,
        train_transform: Callable[[torch.Tensor], torch.Tensor],
        eval_transform: Callable[[torch.Tensor], torch.Tensor],
        min_delta: float,
    ) -> dict:
        """Подбор гиперпараметров кросс-валидацией и Optuna.

        Аргументы:
            train_dataset — обучающий датасет;
            test_dataset — тестовый датасет (необязательно; его лосс только
                логируется и не участвует в отборе);
            param_ranges — диапазоны подбора (по умолчанию DEFAULT_PARAM_RANGES
                класса модели);
            log_dir — папка для файлов логов (hyperparameter_search.log,
                best_params.json);
            best_params — уже известные лучшие гиперпараметры: добавляются
                в study как стартовая итерация;
            verbose — дублировать логи в терминал;
            n_trials — число итераций Optuna;
            max_epochs, patience — бюджет обучения одной модели;
            device — устройство обучения;
            seed — фиксированный seed (сэмплер Optuna и разбиение на фолды);
            n_folds — число фолдов кросс-валидации;
            n_parallel_trials — сколько итераций Optuna обучается одновременно;
            eval_batch_size — размер батча при оценке (val/test);
            warmup_epochs — разогрев lr для AdamW;
            criterion — функция потерь;
            train_transform, eval_transform — аугментации обучения и оценки;
            min_delta — минимальное улучшение val loss для сброса patience.

        Возвращает словарь подобранных гиперпараметров.
        """
        logger = _setup_logger(
            f"{cls.__name__}.search", log_dir, "hyperparameter_search.log", verbose
        )
        ranges = dict(
            cls.DEFAULT_PARAM_RANGES if param_ranges is None else param_ranges
        )

        train_images, train_labels = to_gpu_tensors(train_dataset, device)
        test_images = test_labels = None
        if test_dataset is not None:
            test_images, test_labels = to_gpu_tensors(test_dataset, device)
        meta = dataset_meta(train_images, train_labels)

        study = optuna.create_study(
            direction="minimize",
            sampler=optuna.samplers.TPESampler(seed=seed),
        )
        if best_params is not None:
            study.enqueue_trial(best_params)
            logger.info("Study seeded with known best params: %s", best_params)

        study.optimize(
            lambda trial: cls._objective(
                trial,
                train_images,
                train_labels,
                test_images,
                test_labels,
                ranges,
                meta,
                max_epochs,
                patience,
                logger,
                device=device,
                seed=seed,
                n_folds=n_folds,
                eval_batch_size=eval_batch_size,
                warmup_epochs=warmup_epochs,
                criterion=criterion,
                train_transform=train_transform,
                eval_transform=eval_transform,
                min_delta=min_delta,
            ),
            n_trials=n_trials,
            n_jobs=n_parallel_trials,
        )

        cls._log_best_trial(study, logger)

        found_params = dict(study.best_trial.params)
        params_path = Path(log_dir) / "best_params.json"
        with open(params_path, "w", encoding="utf-8") as f:
            json.dump(found_params, f, indent=2, ensure_ascii=False)
        logger.info("Best hyperparameters saved to %s", params_path)
        return found_params

    @classmethod
    def train_final(
        cls,
        train_dataset: TensorClassificationDataset,
        test_dataset: TensorClassificationDataset | None = None,
        *,
        hyperparameters: dict,
        log_dir: str | Path,
        verbose: bool = True,
        max_epochs: int,
        patience: int,
        device: torch.device,
        seed: int,
        eval_batch_size: int,
        warmup_epochs: int,
        criterion: nn.Module,
        train_transform: Callable[[torch.Tensor], torch.Tensor],
        eval_transform: Callable[[torch.Tensor], torch.Tensor],
        min_delta: float,
    ) -> None:
        """Финальное обучение модели на подобранных гиперпараметрах.

        Выборка делится 9:1, ранняя остановка — по лоссу на малой
        (валидационной) части. Тестовая выборка используется один раз
        для финальной оценки.
        Ничего не возвращает: веса (final_model.pt), гиперпараметры
        (final_model_params.json), история лоссов (history.json) и метрики
        на тесте (test_metrics.json) сохраняются в log_dir.

        Аргументы: hyperparameters — подобранные гиперпараметры; log_dir —
        папка для артефактов; verbose — дублировать логи в терминал;
        max_epochs, patience — бюджет обучения; device — устройство;
        seed — seed перемешивания при разбиении 9:1; eval_batch_size — батч
        при оценке (val/test); warmup_epochs — разогрев lr для AdamW;
        criterion, train_transform, eval_transform — функция потерь и
        трансформации обучения/оценки; min_delta — порог улучшения val loss.
        """
        logger = _setup_logger(
            f"{cls.__name__}.final", log_dir, "final_training.log", verbose
        )
        log_path = Path(log_dir)

        train_images, train_labels = to_gpu_tensors(train_dataset, device)
        meta = dataset_meta(train_images, train_labels)

        n_samples = train_images.size(0)
        indices = list(range(n_samples))
        rng = random.Random(seed)
        rng.shuffle(indices)

        split = int(0.9 * n_samples)
        train_idx, val_idx = indices[:split], indices[split:]

        train_loader = make_loader(
            train_images[train_idx],
            train_labels[train_idx],
            batch_size=hyperparameters["batch_size"],
            shuffle=True,
            drop_last=True,
        )
        val_loader = make_loader(
            train_images[val_idx],
            train_labels[val_idx],
            batch_size=eval_batch_size,
            shuffle=False,
        )

        test_loader = None
        if test_dataset is not None:
            test_images, test_labels = to_gpu_tensors(test_dataset, device)
            test_loader = make_loader(
                test_images, test_labels, batch_size=eval_batch_size, shuffle=False
            )

        model = cls._build_model(hyperparameters, meta).to(device)
        optimizer, scheduler = build_optimizer(model, hyperparameters, warmup_epochs)

        result = train_one_model(
            model,
            train_loader,
            val_loader,
            optimizer,
            scheduler,
            max_epochs=max_epochs,
            patience=patience,
            criterion=criterion,
            train_transform=train_transform,
            eval_transform=eval_transform,
            min_delta=min_delta,
        )
        logger.info(
            "Final model trained %d epochs: train_loss=%.4f val_loss=%.4f",
            result["stopped_epoch"],
            result["best_train_loss"],
            result["best_val_loss"],
        )

        # Тест — один раз на лучших весах, после всего подбора и обучения
        metrics = {
            "train_loss": result["best_train_loss"],
            "val_loss": result["best_val_loss"],
            "epochs": result["stopped_epoch"],
        }
        if test_loader is not None:
            test_loss = evaluate_loss(model, test_loader, criterion, eval_transform)
            test_acc = evaluate_accuracy(model, test_loader, eval_transform)
            logger.info(
                "Final model on TEST: loss=%.4f accuracy=%.4f", test_loss, test_acc
            )
            metrics["test_loss"] = test_loss
            metrics["test_accuracy"] = test_acc

        # Сохранение весов, гиперпараметров, истории лоссов и метрик
        torch.save(model.state_dict(), log_path / "final_model.pt")
        with open(log_path / "final_model_params.json", "w", encoding="utf-8") as f:
            json.dump(hyperparameters, f, indent=2, ensure_ascii=False)
        with open(log_path / "history.json", "w", encoding="utf-8") as f:
            json.dump(result["history"], f, indent=2)
        with open(log_path / "test_metrics.json", "w", encoding="utf-8") as f:
            json.dump(metrics, f, indent=2, ensure_ascii=False)
        logger.info("Artifacts saved to %s", log_path)


class MLPModel(SearchableModelMixin, nn.Module):
    """Многослойный перцептрон: Flatten -> [Linear, BatchNorm, активация, Dropout]*N -> Linear."""

    DEFAULT_PARAM_RANGES: ClassVar[dict] = {
        "n_layers": (1, 4),
        # a >= n_layers + 1, чтобы наименьший скрытый слой имел размер >= 2
        "hidden_size_exp": (4, 11),
        "activation": ("ReLU", "SiLU", "GELU"),
        "dropout": (0.0, 0.5),
        "batch_size": (32, 64, 128, 256, 512, 1024),
        "optimizer": ("AdamW_warmup", "SGD_nesterov"),
        "adamw_lr": (1e-4, 1e-2),
        "adamw_weight_decay": (1e-5, 1e-2),
        "sgd_lr": (1e-3, 1e-1),
    }

    def __init__(
        self,
        in_features: int,
        num_classes: int,
        hidden_size: list[int],
        n_layers: int,
        activation_function: Literal["ReLU", "SiLU", "GELU"],
        dropout: float,
    ):
        super().__init__()

        if len(hidden_size) != n_layers + 1:
            raise ValueError("hidden_size length must be equal to n_layers + 1")

        self.linear_sequential = nn.Sequential(
            nn.Flatten(),
            nn.Linear(in_features, hidden_size[0]),
            nn.BatchNorm1d(hidden_size[0]),
            get_activation(activation_function),
            nn.Dropout(dropout),
        )

        for i in range(n_layers):
            self.linear_sequential += nn.Sequential(
                nn.Linear(hidden_size[i], hidden_size[i + 1]),
                nn.BatchNorm1d(hidden_size[i + 1]),
                get_activation(activation_function),
                nn.Dropout(dropout),
            )

        self.linear_sequential += nn.Sequential(nn.Linear(hidden_size[-1], num_classes))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear_sequential(x)

    @classmethod
    def _sample_params(cls, trial: optuna.Trial, param_ranges: dict) -> dict:
        """Сэмплирование гиперпараметров одной итерации Optuna."""
        r = param_ranges
        n_layers = trial.suggest_int("n_layers", *r["n_layers"])
        params = {
            "n_layers": n_layers,
            # a >= n_layers + 1, чтобы наименьший скрытый слой имел размер >= 2
            "hidden_size_exp": trial.suggest_int(
                "hidden_size_exp",
                max(r["hidden_size_exp"][0], n_layers + 1),
                r["hidden_size_exp"][1],
            ),
            "activation": trial.suggest_categorical(
                "activation", list(r["activation"])
            ),
            "dropout": trial.suggest_float("dropout", *r["dropout"]),
            "batch_size": trial.suggest_categorical(
                "batch_size", list(r["batch_size"])
            ),
            "optimizer": trial.suggest_categorical("optimizer", list(r["optimizer"])),
        }
        if params["optimizer"] == "AdamW_warmup":
            params["adamw_lr"] = trial.suggest_float(
                "adamw_lr", *r["adamw_lr"], log=True
            )
            params["adamw_weight_decay"] = trial.suggest_float(
                "adamw_weight_decay", *r["adamw_weight_decay"], log=True
            )
        else:
            params["sgd_lr"] = trial.suggest_float("sgd_lr", *r["sgd_lr"], log=True)
        return params

    @classmethod
    def _build_model(cls, params: dict, meta: dict) -> nn.Module:
        n_layers = params["n_layers"]
        sizes = layer_sizes(n_layers, params["hidden_size_exp"])
        return cls(
            meta["in_features"],
            meta["num_classes"],
            sizes,
            n_layers,
            params["activation"],
            params["dropout"],
        )

    @classmethod
    def _trial_user_attrs(cls, params: dict) -> dict:
        return {
            "layer_sizes": layer_sizes(params["n_layers"], params["hidden_size_exp"])
        }


class CNNModel(SearchableModelMixin, nn.Module):
    """Свёрточная сеть: 1-2 блока [Conv, Conv, MaxPool, Dropout2d] + MLP-голова."""

    DEFAULT_PARAM_RANGES: ClassVar[dict] = {
        "double_blocks": (False, True),
        "kernel_size": (3, 5),
        # число каналов: 2^exp; в double_blocks второй блок удваивает каналы ещё раз
        "conv_channels_exp": (4, 6),
        "linear_size_exp": (7, 10),
        "activation": ("ReLU", "SiLU", "GELU"),
        "bias": (False, True),
        "dropout_conv": (0.0, 0.3),
        "dropout_linear": (0.0, 0.5),
        "batch_size": (32, 64, 128, 256, 512, 1024),
        "optimizer": ("AdamW_warmup", "SGD_nesterov"),
        "adamw_lr": (1e-4, 1e-2),
        "adamw_weight_decay": (1e-5, 1e-2),
        "sgd_lr": (1e-3, 1e-1),
    }

    def __init__(
        self,
        conv_hidden_size: list[int],
        linear_hidden_size: int,
        double_blocks: bool,
        kernel_size: int,
        activation_function: Literal["ReLU", "SiLU", "GELU"],
        bias: bool,
        dropout: list[float],
    ):
        super().__init__()

        if not (
            (not double_blocks and len(conv_hidden_size) == 2)
            or (double_blocks and len(conv_hidden_size) == 4)
        ):
            raise ValueError(
                "conv_hidden_size length must be equal 4 if double_blocks, else equal 2"
            )
        if not (
            (not double_blocks and len(dropout) == 2)
            or (double_blocks and len(dropout) == 3)
        ):
            raise ValueError(
                "dropout length must be equal 3 if double_blocks, else equal 2"
            )

        padding = kernel_size // 2

        self.conv_block = nn.Sequential(
            nn.Conv2d(
                1,
                conv_hidden_size[0],
                kernel_size=kernel_size,
                padding=padding,
                bias=bias,
            ),
            nn.BatchNorm2d(conv_hidden_size[0]),
            get_activation(activation_function),
            nn.Conv2d(
                conv_hidden_size[0],
                conv_hidden_size[1],
                kernel_size=kernel_size,
                padding=padding,
                bias=False,
            ),
            nn.BatchNorm2d(conv_hidden_size[1]),
            get_activation(activation_function),
            nn.MaxPool2d(2),
            nn.Dropout2d(dropout[0]),
        )

        if double_blocks:
            self.conv_block += nn.Sequential(
                nn.Conv2d(
                    conv_hidden_size[1],
                    conv_hidden_size[2],
                    kernel_size=kernel_size,
                    padding=padding,
                    bias=bias,
                ),
                nn.BatchNorm2d(conv_hidden_size[2]),
                get_activation(activation_function),
                nn.Conv2d(
                    conv_hidden_size[2],
                    conv_hidden_size[3],
                    kernel_size=kernel_size,
                    padding=padding,
                    bias=False,
                ),
                nn.BatchNorm2d(conv_hidden_size[3]),
                get_activation(activation_function),
                nn.MaxPool2d(2),
                nn.Dropout2d(dropout[1]),
            )
            self.linear_block = nn.Sequential(
                nn.Flatten(),
                nn.Linear(conv_hidden_size[-1] * 7 * 7, linear_hidden_size, bias=False),
                nn.BatchNorm1d(linear_hidden_size),
                get_activation(activation_function),
                nn.Dropout(dropout[-1]),
                nn.Linear(linear_hidden_size, 10),
            )
        else:
            self.linear_block = nn.Sequential(
                nn.Flatten(),
                nn.Linear(
                    conv_hidden_size[-1] * 14 * 14, linear_hidden_size, bias=False
                ),
                nn.BatchNorm1d(linear_hidden_size),
                get_activation(activation_function),
                nn.Dropout(dropout[-1]),
                nn.Linear(linear_hidden_size, 10),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear_block(self.conv_block(x))

    @classmethod
    def _arch(cls, params: dict) -> tuple[list[int], int, list[float]]:
        """Размеры свёрток/линейного слоя и dropout'ы из гиперпараметров."""
        exp = params["conv_channels_exp"]
        if params["double_blocks"]:
            conv_sizes = [2**exp, 2 ** (exp + 1), 2 ** (exp + 1), 2 ** (exp + 2)]
            dropout = [
                params["dropout_conv1"],
                params["dropout_conv2"],
                params["dropout_linear"],
            ]
        else:
            conv_sizes = [2**exp, 2 ** (exp + 1)]
            dropout = [params["dropout_conv1"], params["dropout_linear"]]
        return conv_sizes, 2 ** params["linear_size_exp"], dropout

    @classmethod
    def _sample_params(cls, trial: optuna.Trial, param_ranges: dict) -> dict:
        r = param_ranges
        params = {
            "double_blocks": trial.suggest_categorical(
                "double_blocks", list(r["double_blocks"])
            ),
            "conv_channels_exp": trial.suggest_int(
                "conv_channels_exp", *r["conv_channels_exp"]
            ),
            "linear_size_exp": trial.suggest_int(
                "linear_size_exp", *r["linear_size_exp"]
            ),
            "kernel_size": trial.suggest_categorical(
                "kernel_size", list(r["kernel_size"])
            ),
            "activation": trial.suggest_categorical(
                "activation", list(r["activation"])
            ),
            "bias": trial.suggest_categorical("bias", list(r["bias"])),
            "dropout_conv1": trial.suggest_float("dropout_conv1", *r["dropout_conv"]),
            "dropout_linear": trial.suggest_float(
                "dropout_linear", *r["dropout_linear"]
            ),
            "batch_size": trial.suggest_categorical(
                "batch_size", list(r["batch_size"])
            ),
            "optimizer": trial.suggest_categorical("optimizer", list(r["optimizer"])),
        }
        if params["double_blocks"]:
            params["dropout_conv2"] = trial.suggest_float(
                "dropout_conv2", *r["dropout_conv"]
            )
        if params["optimizer"] == "AdamW_warmup":
            params["adamw_lr"] = trial.suggest_float(
                "adamw_lr", *r["adamw_lr"], log=True
            )
            params["adamw_weight_decay"] = trial.suggest_float(
                "adamw_weight_decay", *r["adamw_weight_decay"], log=True
            )
        else:
            params["sgd_lr"] = trial.suggest_float("sgd_lr", *r["sgd_lr"], log=True)
        return params

    @classmethod
    def _build_model(cls, params: dict, meta: dict) -> nn.Module:
        conv_sizes, linear_size, dropout = cls._arch(params)
        return cls(
            conv_sizes,
            linear_size,
            params["double_blocks"],
            params["kernel_size"],
            params["activation"],
            params["bias"],
            dropout,
        )

    @classmethod
    def _trial_user_attrs(cls, params: dict) -> dict:
        conv_sizes, linear_size, _ = cls._arch(params)
        return {"conv_hidden_size": conv_sizes, "linear_hidden_size": linear_size}


class MyMultiheadAttention(nn.Module):
    """Мультиголовое self-attention с объединённой QKV-проекцией.

    Внутри — nn.functional.scaled_dot_product_attention (эффективные
    CUDA-ядра внимания), dropout применяется только в режиме обучения.
    """

    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        dropout: float,
        bias: bool = True,
    ):
        super().__init__()

        if embed_dim % num_heads != 0:
            raise ValueError("embed_dim должен делиться на num_heads нацело")

        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.dropout_p = dropout

        # Объединенная проекция для Query, Key и Value
        self.qkv_proj = nn.Linear(embed_dim, 3 * embed_dim, bias=bias)
        # Финальная проекция после конкатенации голов
        self.out_proj = nn.Linear(embed_dim, embed_dim, bias=bias)
        self.out_dropout = nn.Dropout(dropout)

    def forward(
        self, x: torch.Tensor, attn_mask: torch.Tensor | None = None
    ) -> torch.Tensor:
        B, N, D = x.shape

        # Получаем Q, K, V: (B, N, 3 * D) -> (B, N, 3, num_heads, head_dim)
        qkv = self.qkv_proj(x).reshape(B, N, 3, self.num_heads, self.head_dim)

        # Переставляем оси в (3, B, num_heads, N, head_dim) и распаковываем
        qkv = qkv.permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)  # Каждый тензор формы (B, num_heads, N, head_dim)

        # Вычисляем внимание (FlashAttention / Memory-Efficient kernel)
        # Dropout применяется только в режиме обучения (self.training)
        attn_out = nn.functional.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=attn_mask,
            dropout_p=self.dropout_p if self.training else 0.0,
        )  # (B, num_heads, N, head_dim)

        # Склеиваем головы: (B, num_heads, N, head_dim) -> (B, N, num_heads, head_dim) -> (B, N, D)
        attn_out = attn_out.transpose(1, 2).contiguous().reshape(B, N, D)

        # Выходная проекция
        return self.out_dropout(self.out_proj(attn_out))


class EncodingBlock(nn.Module):
    """Блок трансформера (pre-norm): attention и MLP с остаточными связями."""

    def __init__(self, embed_dim: int, num_heads: int, mlp_dim: int, dropout: float):
        super().__init__()
        self.norm1 = nn.LayerNorm(embed_dim)
        self.attn = MyMultiheadAttention(embed_dim, num_heads, dropout=dropout)

        self.norm2 = nn.LayerNorm(embed_dim)
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, mlp_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(mlp_dim, embed_dim),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Pre-norm: нормализация перед attention/MLP, вокруг — остаточные связи
        x = x + self.attn(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x


class ViTModel(SearchableModelMixin, nn.Module):
    """Vision Transformer: Conv-эмбеддинг патчей + CLS-токен + стек EncodingBlock."""

    DEFAULT_PARAM_RANGES: ClassVar[dict] = {
        # 28 делится на 2, 4 и 7 без остатка
        "patch_size": (2, 4, 7),
        "embed_dim": (64, 128, 192, 256),
        "depth": (1, 6),
        "num_heads": (2, 4, 8),
        # скрытый размер MLP-блока = mlp_ratio * embed_dim
        "mlp_ratio": (2, 3, 4),
        "dropout": (0.0, 0.3),
        "batch_size": (32, 64, 128, 256, 512, 1024),
        "optimizer": ("AdamW_warmup", "SGD_nesterov"),
        # ViT чувствителен к lr: ниже, чем у MLP/CNN, и регуляризация сильнее
        "adamw_lr": (1e-5, 1e-3),
        "adamw_weight_decay": (1e-4, 1e-1),
        "sgd_lr": (1e-3, 1e-1),
    }

    def __init__(
        self,
        img_size: int,
        patch_size: int,
        in_channels: int,
        num_classes: int,
        embed_dim: int,
        depth: int,
        num_heads: int,
        mlp_dim: int,
        dropout: float,
    ):
        super().__init__()

        if img_size % patch_size != 0:
            raise ValueError("img_size должен делиться на patch_size без остатка")

        num_patches = (img_size // patch_size) ** 2

        # 1. Input Image -> Image Tokens
        self.patch_embed = nn.Conv2d(
            in_channels=in_channels,
            out_channels=embed_dim,
            kernel_size=patch_size,
            stride=patch_size,
        )

        # 2. Prediction Token (инициализируем нулями как на схеме, но делаем обучаемым nn.Parameter)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))

        # 3. Position Embedding (для всех токенов: num_patches + 1)
        self.pos_embed = nn.Parameter(torch.randn(1, num_patches + 1, embed_dim) * 0.02)
        self.pos_dropout = nn.Dropout(dropout)

        # 4. Стек Encoding Blocks (глубина depth — гиперпараметр)
        self.blocks = nn.Sequential(
            *[
                EncodingBlock(embed_dim, num_heads, mlp_dim, dropout)
                for _ in range(depth)
            ]
        )

        # 5. Финальная нормализация перед разделением (Norm на схеме)
        self.norm = nn.LayerNorm(embed_dim)

        # 6. Классификационная голова (Linear Layer -> Prediction)
        self.head = nn.Linear(embed_dim, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B = x.shape[0]

        # Разбиение на патчи: (B, C, H, W) -> (B, embed_dim, H/P, W/P) -> (B, num_patches, embed_dim)
        x = self.patch_embed(x)
        x = x.flatten(2).transpose(1, 2)

        # Concatenate Prediction Token в начало последовательности
        cls_tokens = self.cls_token.expand(B, -1, -1)  # (B, 1, embed_dim)
        x = torch.cat((cls_tokens, x), dim=1)  # (B, num_patches + 1, embed_dim)

        # Добавление Position Embedding
        x = self.pos_dropout(x + self.pos_embed)

        # Проход через стек Encoding Blocks
        x = self.blocks(x)

        # Финальный Norm
        x = self.norm(x)

        # Separate: берем только первый токен (Prediction Token), Image Tokens отбрасываем
        cls_out = x[:, 0]  # (B, embed_dim)

        # Linear Layer -> логиты классов
        logits = self.head(cls_out)  # (B, num_classes)
        return logits

    @classmethod
    def _sample_params(cls, trial: optuna.Trial, param_ranges: dict) -> dict:
        r = param_ranges
        embed_dim = trial.suggest_categorical("embed_dim", list(r["embed_dim"]))
        params = {
            "patch_size": trial.suggest_categorical(
                "patch_size", list(r["patch_size"])
            ),
            "embed_dim": embed_dim,
            "depth": trial.suggest_int("depth", *r["depth"]),
            # embed_dim должен делиться на num_heads нацело
            "num_heads": trial.suggest_categorical(
                "num_heads", [h for h in r["num_heads"] if embed_dim % h == 0]
            ),
            "mlp_ratio": trial.suggest_categorical("mlp_ratio", list(r["mlp_ratio"])),
            "dropout": trial.suggest_float("dropout", *r["dropout"]),
            "batch_size": trial.suggest_categorical(
                "batch_size", list(r["batch_size"])
            ),
            "optimizer": trial.suggest_categorical("optimizer", list(r["optimizer"])),
        }
        if params["optimizer"] == "AdamW_warmup":
            params["adamw_lr"] = trial.suggest_float(
                "adamw_lr", *r["adamw_lr"], log=True
            )
            params["adamw_weight_decay"] = trial.suggest_float(
                "adamw_weight_decay", *r["adamw_weight_decay"], log=True
            )
        else:
            params["sgd_lr"] = trial.suggest_float("sgd_lr", *r["sgd_lr"], log=True)
        return params

    @classmethod
    def _build_model(cls, params: dict, meta: dict) -> nn.Module:
        return cls(
            img_size=meta["img_size"],
            patch_size=params["patch_size"],
            in_channels=meta["in_channels"],
            num_classes=meta["num_classes"],
            embed_dim=params["embed_dim"],
            depth=params["depth"],
            num_heads=params["num_heads"],
            mlp_dim=params["embed_dim"] * params["mlp_ratio"],
            dropout=params["dropout"],
        )

    @classmethod
    def _trial_user_attrs(cls, params: dict) -> dict:
        return {"mlp_dim": params["embed_dim"] * params["mlp_ratio"]}

class PINNModel(nn.Module):
    centers: torch.Tensor
    scales: torch.Tensor

    def __init__(
        self,
        in_ranges: list[tuple[float, float]],
        out_size: int,
        hidden_sizes: list[int],
        activation_function: Literal["tahn", "SiLU", "GELU", "sin"],
    ):
        super().__init__()

        self.in_size = len(in_ranges)
        self.n_layers = len(hidden_sizes)

        centers = torch.zeros(self.in_size)
        scales = torch.zeros(self.in_size)
        for i in range(self.in_size):
            r = (in_ranges[i][1] - in_ranges[i][0]) / 2
            if r <= 0:
                raise ValueError("negative range in in_ranges")
            centers[i] = in_ranges[i][0] + r
            scales[i] = r

        self.register_buffer("centers", centers)
        self.register_buffer("scales", scales)

        self.sequential = nn.Sequential()
        self.sequential.append(nn.Linear(self.in_size, hidden_sizes[0]))
        self.sequential.append(self.__get_activation(activation_function))
        for i in range(self.n_layers - 1):
            self.sequential.append(nn.Linear(hidden_sizes[i], hidden_sizes[i + 1]))
            self.sequential.append(self.__get_activation(activation_function))
        self.sequential.append(nn.Linear(hidden_sizes[-1], out_size))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm = (x - self.centers) / self.scales
        return self.sequential(norm) 

    def __get_activation(self, activation_name: Literal["tahn", "SiLU", "GELU", "sin"]) -> nn.Tanh | nn.SiLU | nn.GELU | Sin:
        match activation_name:
            case "tahn":
                return nn.Tanh()
            case "SiLU":
                return nn.SiLU()
            case "GELU":
                return nn.GELU()
            case "sin":
                return Sin()
            case _:
                raise ValueError(f"Unknown activation function: {activation_function}")

class Criterion1(nn.Module):
    def __init__(self, model:nn.Module):
        super().__init__()

        self.model = model
        self.inert_k_ic = 0
        self.inert_k_bc_0 = 0
        self.inert_k_bc_1 = 0

    def forward(self, inp:torch.Tensor, out:torch.Tensor):
        ALPHA = 0.1

        # 2. Дифференцируем по всему self.inp с create_graph=True и grad_outputs
        grads = torch.autograd.grad(
            out,
            inp,
            grad_outputs=torch.ones_like(out),
            retain_graph=True,
            create_graph=True,  # Обязательно True для обучения весов!
        )[0]

        grad_x = grads[:, 0:1]
        grad_t = grads[:, 1:2]

        second_grad_x = torch.autograd.grad(
            grad_x, 
            inp, 
            grad_outputs=torch.ones_like(grad_x),
            retain_graph=True, 
            create_graph=True
        )[0][:, 0:1]

        # 3. Используем stack вместо cat для 1D-тензоров
        zeros = torch.zeros_like(inp[:, 0])
        ones = torch.ones_like(inp[:, 0])

        _x_0 = torch.stack((inp[:, 0], zeros), dim=1)
        bounder_x_0 = self.model(_x_0)

        # 4. Включаем requires_grad для граничных точек
        _0_t = torch.stack((zeros, inp[:, 1]), dim=1).requires_grad_(True)
        out_0_t = self.model(_0_t)
        bounder_grad_0_t = torch.autograd.grad(
            out_0_t,
            _0_t,
            grad_outputs=torch.ones_like(out_0_t),
            retain_graph=True,
            create_graph=True,  # Обязательно True!
        )[0][:, 0:1]  # Берем производную именно по x (нулевой столбец)

        _1_t = torch.stack((ones, inp[:, 1]), dim=1).requires_grad_(True)
        out_1_t = self.model(_1_t)
        bounder_grad_1_t = torch.autograd.grad(
            out_1_t,
            _1_t,
            grad_outputs=torch.ones_like(out_1_t),
            retain_graph=True,
            create_graph=True,  # Обязательно True!
        )[0][:, 0:1]

        # 5. Вычисляем невязки (следим за совпадением размерностей)
        pde = torch.flatten(grad_t - second_grad_x).pow(2).sum()
        ic = torch.flatten(bounder_x_0 - torch.sin(inp[:, 0:1])).pow(2).sum()
        bc_0 = torch.flatten(bounder_grad_0_t).pow(2).sum()
        bc_1 = torch.flatten(bounder_grad_1_t).pow(2).sum()

        trainable_params = [p for p in self.model.parameters() if p.requires_grad]
        grad_pde = torch.autograd.grad(
            pde,
            trainable_params,
            retain_graph=True,
        )
        grad_pde_norm = 0
        for t in grad_pde:
            grad_pde_norm += t.flatten().pow(2).sum().item()

        grad_ic = torch.autograd.grad(
            ic,
            trainable_params,
            retain_graph=True,
        )
        grad_ic_norm = 0
        for t in grad_ic:
            grad_ic_norm += t.flatten().pow(2).sum().item()
        k_ic = grad_pde_norm / (grad_ic_norm + EPS)
        self.inert_k_ic = (1 - ALPHA)*self.inert_k_ic + ALPHA*k_ic

        grad_bc_0 = torch.autograd.grad(
            bc_0,
            trainable_params,
            retain_graph=True,
        )
        grad_bc_0_norm = 0
        for t in grad_bc_0:
            grad_bc_0_norm += t.flatten().pow(2).sum().item()
        k_bc_0 = grad_pde_norm / (grad_bc_0_norm + EPS)
        self.inert_k_bc_0 = (1 - ALPHA)*self.inert_k_bc_0 + ALPHA*k_bc_0 

        grad_bc_1 = torch.autograd.grad(
            bc_1,
            trainable_params,
            retain_graph=True,
        )
        grad_bc_1_norm = 0
        for t in grad_bc_1:
            grad_bc_1_norm += t.flatten().pow(2).sum().item()
        k_bc_1 = grad_pde_norm / (grad_bc_1_norm + EPS)
        self.inert_k_bc_1 = (1 - ALPHA)*self.inert_k_bc_1 + ALPHA*k_bc_1

        return pde + self.inert_k_ic*ic + self.inert_k_bc_0*bc_0 + self.inert_k_bc_1*bc_1
        

class Sin(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.sin(x)