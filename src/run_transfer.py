"""
Transfer learning (TP2, Fase 4 / Bonus).

Usa modelos preentrenados en ImageNet (torchvision) y los adapta a las 9 clases:
  - feature extraction : backbone congelado, solo se entrena la cabeza nueva.
  - fine-tuning        : se descongela todo y se ajusta con lr chico.

Guarda results_transfer.csv y el mejor modelo, logueando a MLflow + TensorBoard.

Uso:
    python run_transfer.py                       # resnet18 FE + FT, input 224 (GPU)
    python run_transfer.py --input-size 160 --epochs 20   # más liviano (CPU)
"""

import argparse
import pandas as pd
import torch

from train_utils import run_experiment
from config import DIRS, OUTPUTS, RUNS, ROOT


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input-size", type=int, default=224)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--out", default=str(OUTPUTS / "results_transfer.csv"))
    args = ap.parse_args()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {dev} | input={args.input_size}")

    configs = [
        # resnet18 — feature extraction (lr más alto, solo cabeza)
        dict(model="resnet18", pretrained=True, finetune=False,
             input_size=args.input_size, batch_size=32, lr=1e-3, optimizer="Adam",
             dropout=0.0, weight_decay=1e-4, epochs=args.epochs, es_patience=6,
             num_workers=0),
        # resnet18 — fine-tuning (lr chico, toda la red)
        dict(model="resnet18", pretrained=True, finetune=True,
             input_size=args.input_size, batch_size=32, lr=1e-4, optimizer="Adam",
             dropout=0.0, weight_decay=1e-4, epochs=args.epochs, es_patience=6,
             num_workers=0),
    ]

    results = []
    for hp in configs:
        mode = "finetune" if hp["finetune"] else "featext"
        name = f"{hp['model']}_{mode}"
        print(f"\n=== {name} ===")
        res = run_experiment(hp, DIRS, experiment_name="Transfer_Learning",
                             tb_root=str(RUNS), run_name=name,
                             save_best_path=str(ROOT / f"{name}.pth"), verbose=True)
        res["mode"] = mode
        results.append(res)
        pd.DataFrame(results).to_csv(args.out, index=False)

    df = pd.DataFrame(results)
    cols = [c for c in ["model", "mode", "best_val_accuracy", "best_val_macro_f1",
                        "best_test_accuracy", "best_test_macro_f1", "count_params"]
            if c in df.columns]
    print("\n=== Transfer learning — resultados ===")
    print(df[cols].round(2).to_string(index=False))
    print(f"\nGuardado en {args.out}")


if __name__ == "__main__":
    main()
