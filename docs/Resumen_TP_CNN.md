# Resumen TP2 - Clasificación de lesiones con CNNs

Notas de lo que probé y lo que fui viendo. La teoría más en detalle está en
`Respuestas_TP_CNN.md`, y cada corrida quedó logueada en `results_cnn.csv` /
`results_transfer.csv` y en MLflow/TensorBoard.

Aclaración importante: todos los números son sobre el dataset ya limpio (sin el leakage
que tenía el original), así que no son directamente comparables con el 67% del TP1, que
estaba inflado por imágenes duplicadas.

## Lo que hice, en resumen

1. Limpié el dataset (tenía data leakage: copias de Train que estaban también en Val) y
   lo volví a splitear con estratificación.
2. Entrené una CNN basada en AlexNet (`AlexNetMini`) con búsqueda de hiperparámetros,
   probando variaciones de data augmentation, Dropout y BatchNorm.
3. Sobre este dataset que es chico (588 imágenes de train), la CNN simple del TP1 terminó
   siendo el mejor modelo entrenado desde cero (67.7% en test). AlexNet, al tener muchos
   más parámetros, sobreajusta y queda por debajo.
4. Como bonus probé transfer learning con resnet18, que fue lo que más subió la accuracy.

## La limpieza del dataset

Esto era el "recordatorio" de la consigna y resultó ser lo más importante. Encontré 34
imágenes duplicadas exactas (mismo hash MD5), y 33 de esos grupos eran copias de Train que
estaban también en Val. O sea, data leakage: el modelo validaba sobre imágenes que ya había
usado para entrenar. Se concentraba sobre todo en Atopic Dermatitis y en Tinea Ringworm
Candidiasis.

Lo que hice (en `data_utils.py` y el notebook `1_Preparacion_Dataset.ipynb`):

- Saqué los duplicados exactos por MD5.
- Saqué near-duplicates con perceptual hash (phash, distancia ≤ 5, dentro de cada clase),
  para cazar recortes o recompresiones de la misma foto.
- Volví a splitear con estratificación (70/15/15, seed fija) para que cada clase mantenga
  su proporción en train/val/test.

Quedó: 878 → 842 imágenes únicas → 588 train / 127 val / 127 test. Ahora hay un test que el
modelo nunca ve, que uso para el número final.

## La arquitectura (AlexNetMini)

Está en `helper.py`. Sigue la idea de AlexNet: 5 capas convolucionales con cantidad de
filtros creciente (64→192→384→256→256), el primer filtro grande (11x11) con stride para
bajar rápido la resolución, MaxPool después de los bloques 1, 2 y 5, un AdaptiveAvgPool a
6x6 y un clasificador denso con Dropout.

Dos cosas que cambié respecto del AlexNet original: usé BatchNorm en vez de la Local
Response Normalization (que ya nadie usa), y dejé el tamaño de la capa densa configurable.
El original usa 4096, pero con tan pocas imágenes eso sobreajusta muchísimo, así que por
defecto lo bajé a 1024.

## Experimentos

La grilla que corrí en CPU fue: Dropout {0, 0.5} x BatchNorm {on, off} x augmentation
{none, flips_color}, con Adam y lr=1e-3 y early stopping. En `run_experiments.py` está
también la grilla más grande (`--mode full`) para correr en GPU, que además varía
input_size, batch_size, optimizer, weight_decay y más sets de augmentation.

Mejores corridas por val_accuracy:

| modelo | aug | dropout | BN | val_acc | val_F1 | test_acc | params |
|---|---|---|---|---|---|---|---|
| CNNClassifier (TP1) | flips_color | 0.2 | sí | 69.3% | 0.70 | 67.7% | 1.05M |
| AlexNetMini | none | 0.0 | no | 67.7% | 0.67 | 61.4% | 7.46M |
| AlexNetMini | flips_color | 0.0 | no | 66.1% | 0.66 | 67.7% | 7.46M |
| MLPClassifier | flips_color | 0.3 | - | 53.5% | 0.54 | 48.0% | 6.36M |

Promedios de val_accuracy de AlexNet por cada factor:

| factor | valor | media | máx |
|---|---|---|---|
| augmentation | none / flips_color | 61.2% / 58.5% | 67.7% / 66.1% |
| dropout | 0.0 / 0.5 | 66.1% / 53.5% | 67.7% / 60.6% |
| batchnorm | off / on | 63.2% / 56.5% | 67.7% / 66.9% |

Lo que saqué de las ablaciones:

- Dropout 0.5 fue contraproducente (bajó como 12 puntos de promedio). Con una red ya chica
  y entrenamientos cortos con early stopping, apagar la mitad de las neuronas es demasiada
  regularización y el modelo no llega ni a ajustar. Sin dropout (o con poco) anduvo mejor.
- BatchNorm tampoco ayudó en esta grilla (bajó como 7 puntos). Con batches y dataset chicos
  las estadísticas por batch salen ruidosas. Probablemente en la grilla full, con batches
  más grandes, se dé vuelta.
- La data augmentation en val_accuracy quedó parecida o un poco más abajo, pero achicó la
  brecha entre val y test: la mejor config con flips_color llegó al mismo test (67.7%) casi
  sin caída de val a test, mientras que sin augmentation el mejor val (67.7%) caía a 61.4%
  en test. Así que augmentation sí ayudó a generalizar, que es lo que importa.

Comparando arquitecturas sobre el mismo dataset limpio:

| modelo | val_acc | test_acc | params |
|---|---|---|---|
| MLP | 53.5% | 48.0% | 6.36M |
| CNN simple (TP1) | 69.3% | 67.7% | 1.05M |
| AlexNetMini | 67.7% | 61.4% | 7.46M |

Lo más interesante es que acá tener más capacidad no ayuda: AlexNet tiene 7 veces más
parámetros que la CNN simple y generaliza peor, porque sobreajusta con tan pocas imágenes.
La MLP queda bastante atrás porque ignora la estructura espacial. Esto es justo lo que hace
que tenga sentido probar transfer learning.

## Transfer learning (bonus)

Usé resnet18 preentrenada en ImageNet y la adapté a las 9 clases (`run_transfer.py` y el
notebook 3). Probé las dos estrategias: feature extraction (backbone congelado, entreno solo
la cabeza nueva) y fine-tuning (descongelo todo y ajusto con lr chico). Corrí a 160px en CPU;
en GPU conviene 224.

| modo | val_acc | test_acc | test macro-F1 | params entrenables |
|---|---|---|---|---|
| feature extraction | 70.9% | 81.1% | 0.82 | 4.617 (solo la cabeza) |
| fine-tuning | 77.9% | 85.8% | 0.87 | 11.2M |

Transfer learning gana por bastante. Incluso congelando todo el backbone y entrenando solo
4.617 parámetros (la cabeza lineal), resnet18 llega a 81% de test, más que la mejor CNN
entrenada desde cero (67.7%). Con fine-tuning sube a 85.8% de test y 0.87 de macro-F1, que
es el mejor resultado del TP. Tiene sentido: con un dataset chico, reutilizar features que
ya aprendió de millones de imágenes rinde mucho más que aprenderlas de cero.

## Conclusiones

- Lo más importante terminó siendo limpiar el dataset. Sin sacar el leakage cualquier
  accuracy es ficticia. Entre los modelos entrenados desde cero, el número honesto quedó en
  torno al 67-68% de test (la CNN simple), con 9 clases (el azar es ~11%).
- Para maximizar accuracy con pocos datos, la red grande no alcanza: AlexNet sobreajusta. La
  regularización que más sirvió fue data augmentation; dropout fuerte y BatchNorm no
  ayudaron en esta escala.
- El mejor resultado fue transfer learning: resnet18 con fine-tuning llegó a 85.8% de test,
  unos 18 puntos arriba de la mejor CNN desde cero.
- Como métrica reporté accuracy (que es el objetivo) y también macro-F1, que es más justa con
  el desbalance que hay entre clases (Tinea y Atopic tienen menos imágenes).
- Una salvedad: val y test tienen solo 127 imágenes cada uno, así que hay algo de ruido entre
  los dos (en transfer el test dio incluso más alto que val). La elección del modelo siempre
  la hice por val, y el test lo reporto como número final sin usarlo para elegir.

Ranking final por test accuracy (dataset limpio):

| modelo | test_acc | test macro-F1 |
|---|---|---|
| resnet18 fine-tuning | 85.8% | 0.87 |
| resnet18 feature-extraction | 81.1% | 0.82 |
| CNN simple (TP1) | 67.7% | 0.67 |
| AlexNetMini | 61.4% | 0.58 |
| MLP | 48.0% | 0.44 |

## Para reproducir

```bash
# 1. dataset limpio: correr notebooks/1_Preparacion_Dataset.ipynb
# 2. búsqueda de HP (desde la raíz del repo)
python src/run_experiments.py --mode demo --baselines      # CPU
python src/run_experiments.py --mode full --sample-frac 0.15   # GPU
# 3. transfer learning
python src/run_transfer.py --input-size 224 --epochs 40    # GPU (160/20 en CPU)
# 4. análisis: notebooks 2 y 3
```
