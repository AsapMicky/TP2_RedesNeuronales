# skin-dataset-classification

Clasificación de imágenes de lesiones de piel (9 clases) con PyTorch.

- TP1: baseline con una MLP y una CNN simple, con búsqueda de hiperparámetros,
  regularización y seguimiento en MLflow/TensorBoard.
- TP2 (este entregable): se resuelve el problema con CNNs, tratando de maximizar accuracy.
  Se limpia el dataset (tenía duplicados y leakage), se re-splitea con estratificación, se
  entrena una CNN basada en AlexNet con búsqueda de HP y pruebas de data augmentation,
  Dropout y BatchNorm, y como bonus se prueba transfer learning.

Autor: Miguel A. Obeid
Materia: Redes Neuronales - ITBA - 2026 Q1

## Estructura del repo

```
TP2_RedesNeuronales/
├── notebooks/     notebooks del TP2 (EDA, preparación, CNN, transfer)
├── src/           código Python (modelos, utils, scripts de entrenamiento)
├── docs/          consigna, respuestas y resumen
├── outputs/       logueo de HP (CSVs) y manifest del dataset
├── tp1/           notebooks y respuestas originales del TP1
├── data/          dataset (Split_clean)
├── README.md
└── requirements.txt
```

### notebooks/
| Archivo | Descripción |
|---|---|
| `0_EDA.ipynb` | Análisis exploratorio: clases, resoluciones, muestras. |
| `1_Preparacion_Dataset.ipynb` | Dedup exacto + near-dup y re-split estratificado a `data/Split_clean`. |
| `2_CNN_AlexNet_HP.ipynb` | CNN tipo AlexNet: búsqueda de HP y pruebas de augmentation, Dropout y BatchNorm. |
| `3_Transfer_Learning.ipynb` | (bonus) resnet18 preentrenada: feature extraction y fine-tuning. |

### src/
| Archivo | Descripción |
|---|---|
| `helper.py` | Datasets y modelos: `CustomImageDataset`, `MLPClassifier`, `CNNClassifier`, `AlexNetMini`. |
| `data_utils.py` | Limpieza del dataset: dedup (MD5 + phash) y split estratificado. |
| `train_utils.py` | Entrenamiento: augmentation, armado de modelos (incluye transfer), loop con early stopping, logging a MLflow/TensorBoard, `grid_search`. |
| `run_experiments.py` | Búsqueda de HP de la CNN (grillas demo/full). |
| `run_transfer.py` | Entrenamiento de transfer learning. |
| `config.py` | Rutas del proyecto. |

### docs/ y outputs/
| Archivo | Descripción |
|---|---|
| `docs/Preguntas.md` | Consigna teórica. |
| `docs/Respuestas_TP_CNN.md` | Respuestas del TP2. |
| `docs/Resumen_TP_CNN.md` | Resumen de lo que se probó y se vio. |
| `outputs/results_cnn.csv`, `outputs/results_transfer.csv` | Logueo de los HP de cada corrida. |
| `outputs/manifest.csv` | Trazabilidad del dataset limpio (origen → destino). |

## Datos

El TP2 trabaja sobre el dataset limpio que genera el notebook 1:

```
data/Split_clean/
├── train/   (70%)
├── val/     (15%)
└── test/    (15%)
```

Se parte de `data/Split_smol/{train,val}` (el original, con duplicados) y el notebook 1 lo
deduplica y re-splitea con estratificación.

## Entorno

```bash
conda create -n skin python=3.12 -y
conda activate skin
pip install -r requirements.txt
```

El código usa GPU si está disponible y si no CPU. Para GPU hay que instalar el build de
PyTorch con CUDA.

## Cómo correr (TP2)

```bash
# 1) limpiar y re-splitear el dataset -> data/Split_clean
#    correr notebooks/1_Preparacion_Dataset.ipynb

# 2) búsqueda de HP de la CNN tipo AlexNet (correr desde la raíz del repo)
python src/run_experiments.py --mode demo --baselines      # CPU (~20 min)
python src/run_experiments.py --mode full --sample-frac 0.15   # GPU (grilla grande)

# 3) transfer learning (bonus)
python src/run_transfer.py --input-size 224 --epochs 40    # GPU
python src/run_transfer.py --input-size 160 --epochs 20    # CPU

# 4) analizar resultados -> notebooks/2_CNN_AlexNet_HP.ipynb y notebooks/3_Transfer_Learning.ipynb
```

Para ver los experimentos:
- MLflow: `mlflow ui` y abrir http://localhost:5000
- TensorBoard: `tensorboard --logdir=runs`

En Windows conviene no correr el entrenamiento y `mlflow ui` al mismo tiempo, porque bloquean
los mismos archivos. Primero se entrena y después se abre la interfaz.

## Resultados

Todos los números son sobre el dataset ya limpio (sin leakage), así que no son comparables
directo con el 67% del TP1, que estaba inflado por los duplicados.

| Modelo | val_accuracy | test_accuracy | Parámetros |
|--------|--------------|---------------|------------|
| MLP (baseline) | 53.5% | 48.0% | 6.36M |
| CNN simple (TP1) | 69.3% | 67.7% | 1.05M |
| AlexNetMini | 67.7% | 61.4% | 7.46M |
| resnet18 (feature extraction) | 70.9% | 81.1% | 11.2M (4.6k entrenables) |
| resnet18 (fine-tuning) | 77.9% | 85.8% | 11.2M |

El mejor resultado fue resnet18 con fine-tuning: 85.8% de test (0.87 de macro-F1). El detalle,
las pruebas y las decisiones están en `Resumen_TP_CNN.md` y `Respuestas_TP_CNN.md`.
