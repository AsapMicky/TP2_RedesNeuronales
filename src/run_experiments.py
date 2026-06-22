"""
Búsqueda de hiperparámetros para la CNN estilo AlexNet (TP2, Fase 3).

Separa el CÓMPUTO (este script: corre la grilla, loguea a MLflow + TensorBoard y
guarda un CSV) de la PRESENTACIÓN (el notebook 2 lee el CSV y arma tablas/plots).

Uso:
    python run_experiments.py --mode demo        # grilla reducida, corre en CPU
    python run_experiments.py --mode full        # grilla completa, pensada para GPU
    python run_experiments.py --mode full --sample-frac 0.15 --max-runs 60

El modo `full` define el espacio que conviene barrer en GPU; `demo` es un subconjunto
que corre en CPU en tiempo razonable y cubre igual las ablaciones que pide la consigna
(variaciones de data augmentation, Dropout y Batch Normalization).
"""

import argparse
import pandas as pd
import torch

from train_utils import grid_search, run_experiment
from config import DIRS, OUTPUTS, RUNS

# Grilla COMPLETA (GPU). 384 combos -> usar --sample-frac para submuestrear.
FULL = dict(
    model="AlexNetMini",
    input_size=[128],
    batch_size=[32, 64],
    lr=[1e-3, 1e-4],
    optimizer=["Adam", "SGD"],
    dropout=[0.0, 0.3, 0.5],          # regularización: Dropout
    batchnorm=[True, False],          # regularización: Batch Normalization
    fc_size=[1024],
    aug_set=["none", "flips", "flips_color", "affine"],  # data augmentation
    weight_decay=[0.0, 1e-4],         # regularización: L2
    epochs=60,
    es_patience=8,
    init="he",
    num_workers=0,
)

# Grilla DEMO (CPU). 2x2x2 = 8 combos sobre las ablaciones centrales.
DEMO = dict(
    model="AlexNetMini",
    input_size=96,
    batch_size=32,
    lr=1e-3,
    optimizer="Adam",
    dropout=[0.0, 0.5],               # con / sin Dropout
    batchnorm=[True, False],          # con / sin BatchNorm
    fc_size=512,
    aug_set=["none", "flips_color"],  # sin / con data augmentation
    weight_decay=1e-4,
    epochs=30,
    es_patience=6,
    init="he",
    num_workers=0,
)


def run_baselines():
    """Baselines de referencia para comparar contra AlexNet (mismo dataset limpio)."""
    base = []
    common = dict(input_size=64, batch_size=32, lr=1e-3, optimizer="Adam",
                  epochs=30, es_patience=6, weight_decay=0.0, num_workers=0,
                  aug_set="flips_color")
    # MLP (como el TP1) y la CNN simple del TP1, ahora sobre el dataset SIN leakage.
    for model, extra in [
        ("MLPClassifier", dict(dropout=0.3)),
        ("CNNClassifier", dict(dropout=0.2, batchnorm=True)),
    ]:
        hp = dict(model=model, **common, **extra)
        print(f"[baseline] {model}")
        base.append(run_experiment(hp, DIRS, run_name=f"baseline_{model}",
                                   tb_root=str(RUNS)))
    return base


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["demo", "full"], default="demo")
    ap.add_argument("--sample-frac", type=float, default=1.0)
    ap.add_argument("--max-runs", type=int, default=None)
    ap.add_argument("--baselines", action="store_true",
                    help="correr también MLP y CNN simple como referencia")
    ap.add_argument("--out", default=str(OUTPUTS / "results_cnn.csv"))
    args = ap.parse_args()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {dev} | modo: {args.mode}")

    results = []
    if args.baselines:
        results += run_baselines()

    space = DEMO if args.mode == "demo" else FULL
    results += grid_search(
        space, DIRS, experiment_name="Clasificador_CNN", tb_root=str(RUNS),
        sample_frac=args.sample_frac, max_runs=args.max_runs,
        results_csv=args.out, use_mlflow=True, verbose=True,
    )

    df = pd.DataFrame(results)
    df.to_csv(args.out, index=False)
    cols = [c for c in ["model", "aug_set", "dropout", "batchnorm", "lr",
                        "optimizer", "best_val_accuracy", "best_val_macro_f1",
                        "best_test_accuracy", "count_params"] if c in df.columns]
    print("\n=== Top 10 por val_accuracy ===")
    print(df.sort_values("best_val_accuracy", ascending=False)[cols].head(10)
            .to_string(index=False))
    print(f"\nGuardado en {args.out} ({len(df)} runs)")


if __name__ == "__main__":
    main()
