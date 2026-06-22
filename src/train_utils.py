"""
Motor de entrenamiento reutilizable para el TP2 (CNN).

Centraliza todo lo que comparten los notebooks de experimentos y de transfer
learning, para que los notebooks queden limpios y los resultados sean
comparables:

    - build_transforms / AUG_SETS : pipelines de Albumentations (data augmentation).
    - build_model                 : factory (CNNClassifier, AlexNetMini, transfer).
    - run_experiment              : entrena 1 config, con early stopping + logging
                                    a MLflow y TensorBoard, y devuelve las métricas.
    - grid_search                 : recorre un espacio de hiperparámetros.

Métricas: además de accuracy (objetivo de la consigna) se loguea macro-F1, que es
más honesto con el desbalance de clases (Tinea / Atopic tienen menos imágenes).
"""

import os
import io
import time
import itertools
import random

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

import albumentations as A
from albumentations.pytorch import ToTensorV2

import matplotlib.pyplot as plt
from sklearn.metrics import (
    confusion_matrix, ConfusionMatrixDisplay,
    classification_report, f1_score,
)
import mlflow
import mlflow.pytorch

from helper import (
    CustomImageDataset, MLPClassifier, MLPClassifierBN,
    CNNClassifier, AlexNetMini, count_parameters, plot_to_tensorboard,
)

# Estadísticas de ImageNet (las que ya usaba el TP1; necesarias para transfer).
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


# --------------------------------------------------------------------------- #
# Data augmentation
# --------------------------------------------------------------------------- #
def _aug_list(name):
    """Devuelve la lista de transformaciones de augmentation (solo train)
    para un 'set' nombrado. Nombrarlos permite loguearlos y comparar prolijo."""
    if name == "none":
        return []
    if name == "flips":
        return [A.HorizontalFlip(p=0.5), A.VerticalFlip(p=0.5)]
    if name == "flips_color":
        return [
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.5),
            A.RandomBrightnessContrast(brightness_limit=0.2,
                                       contrast_limit=0.2, p=0.5),
        ]
    if name == "affine":
        return [
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.5),
            A.RandomBrightnessContrast(brightness_limit=0.2,
                                       contrast_limit=0.2, p=0.5),
            A.Affine(scale=(0.9, 1.1), translate_percent=0.05,
                     rotate=(-15, 15), p=0.5),
        ]
    raise ValueError(f"aug set desconocido: {name}")


AUG_SETS = ["none", "flips", "flips_color", "affine"]


def build_transforms(input_size, aug_set="none"):
    """(train_tf, eval_tf). El eval no lleva augmentation, solo resize+normalize."""
    norm = A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)
    train_tf = A.Compose(
        [A.Resize(input_size, input_size)] + _aug_list(aug_set) + [norm, ToTensorV2()]
    )
    eval_tf = A.Compose([A.Resize(input_size, input_size), norm, ToTensorV2()])
    return train_tf, eval_tf


def make_loaders(dirs, input_size, aug_set, batch_size, num_workers=0):
    """Crea DataLoaders para los splits disponibles en `dirs`
    (dict {'train':..., 'val':..., 'test':...}). Devuelve (loaders, classes)."""
    train_tf, eval_tf = build_transforms(input_size, aug_set)
    loaders, classes = {}, None
    for split, path in dirs.items():
        tf = train_tf if split == "train" else eval_tf
        ds = CustomImageDataset(path, transform=tf)
        if split == "train":
            classes = list(ds.label_encoder.classes_)
        loaders[split] = DataLoader(
            ds, batch_size=batch_size, shuffle=(split == "train"),
            num_workers=num_workers,
        )
    return loaders, classes


# --------------------------------------------------------------------------- #
# Factory de modelos (incluye transfer learning)
# --------------------------------------------------------------------------- #
def build_model(hparams, num_classes, device):
    """Construye el modelo según hparams['model'].

    Modelos desde cero: 'MLPClassifier', 'MLPClassifierBN', 'CNNClassifier',
    'AlexNetMini'.
    Transfer learning (torchvision, pesos ImageNet): 'resnet18', 'alexnet'.
        - hparams['finetune']=False  -> feature extraction (backbone congelado).
        - hparams['finetune']=True   -> fine-tuning (todo entrenable).
    """
    name = hparams["model"]
    inp = hparams.get("input_size", 128)
    dropout = hparams.get("dropout", 0.0)

    if name == "MLPClassifier":
        m = MLPClassifier(input_size=inp * inp * 3, dropout=dropout,
                          num_classes=num_classes)
    elif name == "MLPClassifierBN":
        m = MLPClassifierBN(input_size=inp * inp * 3, dropout=dropout,
                            num_classes=num_classes)
    elif name == "CNNClassifier":
        m = CNNClassifier(input_size=inp, dropout=dropout,
                          num_classes=num_classes,
                          batchnorm=hparams.get("batchnorm", False))
    elif name == "AlexNetMini":
        m = AlexNetMini(num_classes=num_classes, input_size=inp,
                        dropout=dropout, batchnorm=hparams.get("batchnorm", True),
                        fc_size=hparams.get("fc_size", 1024))
        if hparams.get("init"):
            m.init_weights(hparams["init"])
    elif name in ("resnet18", "alexnet"):
        m = _build_transfer(name, num_classes, hparams)
    else:
        raise ValueError(f"modelo desconocido: {name}")
    return m.to(device)


def _build_transfer(name, num_classes, hparams):
    """Modelo preentrenado de torchvision con la última capa adaptada a 9 clases."""
    import torchvision.models as tvm

    finetune = hparams.get("finetune", False)
    if name == "resnet18":
        weights = tvm.ResNet18_Weights.IMAGENET1K_V1 if hparams.get("pretrained", True) else None
        m = tvm.resnet18(weights=weights)
        if not finetune:
            for p in m.parameters():
                p.requires_grad = False
        m.fc = nn.Linear(m.fc.in_features, num_classes)  # nueva cabeza (entrenable)
    elif name == "alexnet":
        weights = tvm.AlexNet_Weights.IMAGENET1K_V1 if hparams.get("pretrained", True) else None
        m = tvm.alexnet(weights=weights)
        if not finetune:
            for p in m.parameters():  # congela todo; solo la cabeza nueva entrena
                p.requires_grad = False
        m.classifier[6] = nn.Linear(m.classifier[6].in_features, num_classes)
    return m


def build_optimizer(model, hparams):
    params = [p for p in model.parameters() if p.requires_grad]
    lr = hparams["lr"]
    wd = hparams.get("weight_decay", 0.0)
    if hparams["optimizer"] == "Adam":
        return optim.Adam(params, lr=lr, weight_decay=wd)
    return optim.SGD(params, lr=lr, momentum=0.9, weight_decay=wd)


# --------------------------------------------------------------------------- #
# Evaluación + logging de reportes
# --------------------------------------------------------------------------- #
@torch.no_grad()
def _collect_preds(model, loader, device):
    model.eval()
    preds, labels = [], []
    for images, y in loader:
        out = model(images.to(device))
        preds.extend(out.argmax(1).cpu().numpy())
        labels.extend(y.numpy())
    return np.array(labels), np.array(preds)


def log_reports(model, loader, device, classes, step, writer=None,
                prefix="val", use_mlflow=True):
    """Matriz de confusión (a MLflow + TB) y classification report (texto)."""
    y_true, y_pred = _collect_preds(model, loader, device)

    cm = confusion_matrix(y_true, y_pred, labels=range(len(classes)))
    fig, ax = plt.subplots(figsize=(6, 6))
    ConfusionMatrixDisplay(cm, display_labels=classes).plot(
        ax=ax, cmap="Blues", xticks_rotation=45, colorbar=False)
    ax.set_title(f"{prefix} — confusion matrix")
    fig.tight_layout()

    if use_mlflow:
        path = f"cm_{prefix}_{step}.png"
        fig.savefig(path)
        mlflow.log_artifact(path)
        os.remove(path)
    if writer is not None:
        plot_to_tensorboard(fig, writer, f"{prefix}/confusion_matrix", step)
    else:
        plt.close(fig)

    report = classification_report(y_true, y_pred, target_names=classes,
                                   zero_division=0)
    if writer is not None:
        writer.add_text(f"{prefix}/classification_report", f"<pre>{report}</pre>", step)
    return report


def evaluate(model, loader, criterion, device, classes, writer=None,
             epoch=None, prefix="val"):
    """Devuelve (loss, accuracy, macro_f1)."""
    model.eval()
    loss_sum, correct, total = 0.0, 0, 0
    y_true, y_pred = [], []
    with torch.no_grad():
        for i, (images, labels) in enumerate(loader):
            images, labels = images.to(device), labels.to(device)
            out = model(images)
            loss_sum += criterion(out, labels).item()
            preds = out.argmax(1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)
            y_true.extend(labels.cpu().numpy())
            y_pred.extend(preds.cpu().numpy())
            if writer is not None and i == 0 and epoch is not None:
                import torchvision.utils as vutils
                grid = vutils.make_grid(images[:8].cpu(), normalize=True)
                writer.add_image(f"{prefix}/images", grid, global_step=epoch)

    acc = 100.0 * correct / total
    avg_loss = loss_sum / len(loader)
    macro_f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)
    if writer is not None and epoch is not None:
        writer.add_scalar(f"{prefix}/loss", avg_loss, epoch)
        writer.add_scalar(f"{prefix}/accuracy", acc, epoch)
        writer.add_scalar(f"{prefix}/macro_f1", macro_f1, epoch)
    return avg_loss, acc, macro_f1


# --------------------------------------------------------------------------- #
# Un experimento = una configuración de hiperparámetros
# --------------------------------------------------------------------------- #
def run_experiment(hparams, dirs, experiment_name="Clasificador_CNN",
                   tb_root="runs", device=None, use_mlflow=True,
                   run_name=None, verbose=False, save_best_path=None):
    """Entrena una configuración con early stopping y la loguea.

    Selección del mejor modelo: por **val_accuracy** (objetivo de la consigna).
    Devuelve un dict con las mejores métricas e hiperparámetros.
    """
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")

    loaders, classes = make_loaders(
        dirs, hparams["input_size"], hparams.get("aug_set", "none"),
        hparams["batch_size"], num_workers=hparams.get("num_workers", 0),
    )
    num_classes = len(classes)

    model = build_model(hparams, num_classes, device)
    criterion = nn.CrossEntropyLoss()
    optimizer = build_optimizer(model, hparams)

    hp_log = dict(hparams)
    hp_log["count_params"] = count_parameters(model)
    hp_log["num_classes"] = num_classes

    run_name = run_name or f"{hparams['model']}_{int(time.time()*1000) % 100000}"
    writer = SummaryWriter(log_dir=os.path.join(tb_root, run_name))

    best = {"val_accuracy": -1, "val_loss": None, "val_macro_f1": None,
            "train_accuracy": None, "train_loss": None, "epoch": -1}

    if use_mlflow:
        mlflow.set_experiment(experiment_name)
    ctx = mlflow.start_run(run_name=run_name) if use_mlflow else _NullCtx()
    with ctx:
        if use_mlflow:
            mlflow.log_params(hp_log)
        patience = hparams.get("es_patience", 7)
        for epoch in range(hparams["epochs"]):
            model.train()
            run_loss, correct, total = 0.0, 0, 0
            for images, labels in loaders["train"]:
                images, labels = images.to(device), labels.to(device)
                optimizer.zero_grad()
                out = model(images)
                loss = criterion(out, labels)
                loss.backward()
                optimizer.step()
                run_loss += loss.item()
                correct += (out.argmax(1) == labels).sum().item()
                total += labels.size(0)

            train_loss = run_loss / len(loaders["train"])
            train_acc = 100.0 * correct / total
            val_loss, val_acc, val_f1 = evaluate(
                model, loaders["val"], criterion, device, classes,
                writer=writer, epoch=epoch, prefix="val")

            writer.add_scalar("train/loss", train_loss, epoch)
            writer.add_scalar("train/accuracy", train_acc, epoch)
            if use_mlflow:
                mlflow.log_metrics({
                    "train_loss": train_loss, "train_accuracy": train_acc,
                    "val_loss": val_loss, "val_accuracy": val_acc,
                    "val_macro_f1": val_f1,
                }, step=epoch)

            if verbose:
                print(f"  e{epoch:03d} train_acc={train_acc:5.1f} "
                      f"val_acc={val_acc:5.1f} val_f1={val_f1:.3f}")

            if val_acc > best["val_accuracy"]:
                best.update(val_accuracy=val_acc, val_loss=val_loss,
                            val_macro_f1=val_f1, train_accuracy=train_acc,
                            train_loss=train_loss, epoch=epoch)
                if save_best_path:
                    torch.save(model.state_dict(), save_best_path)
                _best_state = {k: v.detach().cpu().clone()
                               for k, v in model.state_dict().items()}
            elif epoch > best["epoch"] + patience:
                if verbose:
                    print(f"  early stopping en epoch {epoch}")
                break

        # Reporte final con el MEJOR modelo (recargado) sobre val (y test si está).
        model.load_state_dict(_best_state)
        log_reports(model, loaders["val"], device, classes,
                    step=best["epoch"], writer=writer, prefix="val",
                    use_mlflow=use_mlflow)
        if "test" in loaders:
            test_loss, test_acc, test_f1 = evaluate(
                model, loaders["test"], criterion, device, classes, prefix="test")
            best.update(test_accuracy=test_acc, test_loss=test_loss,
                        test_macro_f1=test_f1)
            log_reports(model, loaders["test"], device, classes,
                        step=best["epoch"], writer=writer, prefix="test",
                        use_mlflow=use_mlflow)
            if use_mlflow:
                mlflow.log_metrics({"test_accuracy": test_acc,
                                    "test_loss": test_loss,
                                    "test_macro_f1": test_f1})

        if use_mlflow:
            mlflow.log_metrics({
                "best_val_accuracy": best["val_accuracy"],
                "best_val_macro_f1": best["val_macro_f1"],
                "best_epoch": best["epoch"],
            })

    writer.close()
    result = {**hp_log, **{f"best_{k}": v for k, v in best.items()}}
    return result


class _NullCtx:
    """Context manager nulo para correr sin MLflow (smoke tests)."""
    def __enter__(self): return self
    def __exit__(self, *a): return False


# --------------------------------------------------------------------------- #
# Búsqueda de hiperparámetros
# --------------------------------------------------------------------------- #
def grid_search(space, dirs, experiment_name="Clasificador_CNN",
                tb_root="runs", sample_frac=1.0, max_runs=None, seed=42,
                results_csv=None, use_mlflow=True, verbose=True):
    """Recorre el producto cartesiano de los valores-lista de `space`.

    Las claves cuyo valor es lista se iteran; las escalares son fijas.
    `sample_frac` submuestrea combos al azar (como el `np.random.rand()<0.05`
    del TP1, pero reproducible); `max_runs` recorta la cantidad total.
    Devuelve la lista de resultados (un dict por run).
    """
    list_keys = [k for k, v in space.items() if isinstance(v, list)]
    fixed = {k: v for k, v in space.items() if not isinstance(v, list)}
    combos = list(itertools.product(*[space[k] for k in list_keys]))

    rng = random.Random(seed)
    if sample_frac < 1.0:
        combos = [c for c in combos if rng.random() < sample_frac]
    rng.shuffle(combos)
    if max_runs:
        combos = combos[:max_runs]

    print(f"Grid: {len(combos)} configuraciones a entrenar")
    results = []
    for i, combo in enumerate(combos, 1):
        hp = dict(fixed)
        hp.update(dict(zip(list_keys, combo)))
        tag = "_".join(f"{k}{hp[k]}" for k in list_keys)
        if verbose:
            print(f"[{i}/{len(combos)}] {tag}")
        res = run_experiment(hp, dirs, experiment_name=experiment_name,
                             tb_root=tb_root, use_mlflow=use_mlflow,
                             run_name=f"{hp['model']}_{i:03d}", verbose=False)
        results.append(res)
        if results_csv:
            import pandas as pd
            pd.DataFrame(results).to_csv(results_csv, index=False)
    return results
