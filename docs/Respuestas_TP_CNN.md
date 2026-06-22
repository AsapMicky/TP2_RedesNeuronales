# Respuestas TP2 - Clasificación de lesiones con CNNs

Continuación del TP1. Ahora el foco es resolver el problema con CNNs, maximizar accuracy y
dejar registro de las decisiones. El cambio más grande respecto del TP1 es que limpié el
dataset (tenía leakage entre train y val) y volví a splitear con estratificación, así que los
números de acá son honestos y no se comparan directo con el 67% inflado del TP1. Los
resultados completos están en `Resumen_TP_CNN.md` y en MLflow.

## 0. Decisión previa: limpiar el dataset

Esto era el recordatorio de la consigna. En `data/Split_smol` había 34 imágenes duplicadas
exactas (mismo MD5), y 33 de esos grupos eran copias de Train que también estaban en Val. Eso
es data leakage: el modelo veía en validación imágenes idénticas a las de entrenamiento, sobre
todo en Atopic Dermatitis y Tinea Ringworm Candidiasis, y por eso la accuracy salía inflada.

Lo que hice (notebook `1_Preparacion_Dataset.ipynb`, lógica en `data_utils.py`):

1. Junté train + val en un pool por clase.
2. Dedup exacto por MD5, que es lo que mata el leakage.
3. Dedup near-duplicate con perceptual hash (Hamming ≤ 5, dentro de la misma clase). Los
   pares entre clases distintas los reporto pero no los borro, por si son mislabels.
4. Re-split estratificado 70/15/15 con seed fija, a `data/Split_clean/{train,val,test}`. Así
   queda un test que nunca se usa para entrenar ni elegir.

Quedó: 878 → 842 imágenes → 588 train / 127 val / 127 test.

## 1. Dataset y Preprocesamiento

¿Por qué redimensionar a un tamaño fijo? Básicamente para poder armar los batches como
tensores rectangulares, y porque la parte densa final espera una entrada fija. Las
convoluciones en sí toleran cualquier H×W, y como `AlexNetMini` usa un AdaptiveAvgPool antes
del clasificador, la red termina siendo robusta al tamaño de entrada igual.

Ventajas de Albumentations vs torchvision.transforms: es más rápida (está sobre OpenCV/NumPy
y vectorizada) y trae transformaciones espaciales más ricas (Affine, ShiftScaleRotate, etc.),
que son útiles para data augmentation en imágenes. En este TP armé sets de augmentation con
nombre (none, flips, flips_color, affine) en `train_utils.py` para poder compararlos.

¿Qué hace A.Normalize()? Resta una media y divide por un desvío, por canal (uso las stats de
ImageNet). Centra las entradas en ~0 con varianza parecida, lo que hace que los gradientes
estén mejor escalados y converja más rápido y estable. Además es imprescindible para transfer
learning, porque la resnet18 preentrenada espera exactamente esa normalización.

¿Por qué ToTensorV2() al final? Porque convierte el array NumPy en formato HWC al tensor de
PyTorch en CHW (canales primero), que es lo que esperan las Conv2d. Va al final, después del
Normalize, porque las operaciones numéricas trabajan sobre NumPy.

## 2. Arquitectura: de la MLP a la CNN tipo AlexNet

¿Por qué CNN y no MLP? La MLP aplana la imagen y pierde toda la estructura espacial: cada
píxel pasa a ser una entrada independiente, no aprovecha que los píxeles vecinos están
correlacionados, no es invariante a traslaciones, y la primera capa tiene muchísimos
parámetros. La CNN usa filtros convolucionales que detectan patrones locales y los comparte
en toda la imagen (weight sharing): consigue invariancia a traslación y muchos menos
parámetros, y apilando capas arma una jerarquía de features de simple a complejo. En la
práctica la CNN simple ya le ganó bastante a la MLP.

La arquitectura que usé es `AlexNetMini`, basada en AlexNet. Tiene 5 capas convolucionales
con filtros crecientes (64→192→384→256→256), el primer filtro de 11x11 con stride 4 para bajar
rápido la resolución, MaxPool después de los bloques 1, 2 y 5, un AdaptiveAvgPool a 6x6 y un
clasificador denso con Dropout. Le cambié dos cosas del original: puse BatchNorm en lugar de
la Local Response Normalization (que ya no se usa), y dejé configurable el tamaño de la capa
densa. El original usa 4096, pero con ~600 imágenes eso sobreajusta muchísimo, así que por
defecto la bajé a 1024.

¿Qué hace el Flatten / el pasaje de conv a denso? Después de las convoluciones y el
AdaptiveAvgPool, se aplana el tensor (batch, C, 6, 6) a (batch, C*6*6) para que entre al
clasificador denso.

¿Qué activación usé y por qué no Sigmoid o Tanh? ReLU. Sigmoid/Tanh se saturan y su derivada
tiende a cero (gradientes que se desvanecen), lo que frena el aprendizaje en redes profundas.
ReLU no se satura para positivos, es barata y converge más rápido. Fue de hecho una de las
claves del éxito de AlexNet.

¿Qué cambiar si aumenta el tamaño de entrada? En `AlexNetMini`, gracias al AdaptiveAvgPool,
no hace falta tocar nada en la cabeza densa: la red acepta distintos input_size sin recalcular
dimensiones. Esto es distinto de la CNN del TP1, donde el Linear final dependía de
(input_size//4)**2*32 y había que recalcularlo.

## 3. Entrenamiento y Optimización

optimizer.zero_grad() resetea los gradientes acumulados. PyTorch los suma en cada backward(),
así que si no los pongo en cero al inicio de la iteración, se mezclan con los del batch
anterior y el paso de optimización queda mal.

CrossEntropyLoss() porque es clasificación multiclase con clases excluyentes. Ya combina
LogSoftmax + NLLLoss adentro, así que recibe los logits crudos (no hay que aplicar softmax a
mano) y los labels como enteros, que es lo que devuelve el LabelEncoder.

El batch_size: uno grande da un gradiente más estable y aprovecha mejor la GPU, pero usa más
memoria y a veces generaliza un poco peor. Uno chico mete más ruido (que actúa como
regularización suave) pero es más lento e inestable. También interactúa con el lr: batches más
grandes suelen tolerar lr más alto. Probé {32, 64} en la grilla.

Si no usara model.eval() en validación, Dropout y BatchNorm se comportarían como en
entrenamiento (Dropout seguiría apagando neuronas, BatchNorm usaría las stats del batch en vez
de las acumuladas), y la validación saldría ruidosa e incorrecta. En `train_utils.evaluate()`
se llama eval() y torch.no_grad().

## 4. Validación y Evaluación

70% en val y 90% en train es la firma del overfitting: memoriza el train pero no generaliza.
Se ataca con regularización (dropout, weight decay, augmentation), simplificando el modelo o
consiguiendo más datos.

Métricas más relevantes que accuracy: cuando las clases están desbalanceadas (acá Tinea y
Atopic tienen menos imágenes) la accuracy engaña. Por eso loguié también macro-F1, que pesa
igual a todas las clases, y miro precision/recall por clase. En un contexto médico importa
sobre todo el recall de las clases malignas, porque un falso negativo es más caro que un falso
positivo.

La matriz de confusión muestra con qué se confunde cada clase, no solo cuánto acerto en total:
qué pares de lesiones se mezclan, qué clases nunca se predicen, si hay sesgo hacia una
categoría. La loguié para train/val/test.

precision, recall y f1: precision es de lo que predije como X cuánto era realmente X (mide
falsos positivos), recall es de los X reales cuántos detecté (mide falsos negativos), y F1 es
la media armónica de las dos, que es alta solo si las dos son altas. Sirve como resumen
balanceado cuando hay desbalance.

## 5. TensorBoard y Logging (y MLflow)

Ventajas de TensorBoard: ver las curvas de loss/accuracy en vivo, detectar overfitting o
divergencia temprano, comparar experimentos e inspeccionar imágenes, histogramas y la matriz
de confusión, todo en una interfaz.

add_scalar loguea un número por paso (las curvas), add_image guarda una imagen o grilla (los
batches de validación, la matriz de confusión como figura) y add_text guarda texto (el
classification report).

Guardar imágenes de validación sirve de control visual: confirmar que la normalización y el
augmentation no rompieron las imágenes y ver qué entra realmente a la red.

Para comparar experimentos, cada run va a su subcarpeta dentro de runs/ y TensorBoard los
superpone. Además usé MLflow (mlflow ui), que es más cómodo para comparar hiperparámetros
entre muchas corridas y guardar artefactos (modelo, matrices, reportes).

## 6. Generalización y Transferencia

Para un dataset con 100 clases, lo mínimo es poner num_classes=100 (igual se infiere del
dataset), pero conviene además una red más grande o transfer learning, asegurar suficientes
ejemplos por clase y mirar métricas macro y top-k.

La CNN suele ganarle a la MLP en imágenes por el weight sharing, la invariancia a traslación,
la jerarquía de features y los muchos menos parámetros. Acá se confirmó.

Con muy pocas imágenes por clase pasa overfitting fuerte, las métricas salen ruidosas y las
clases chicas casi no se aprenden. Es justo el caso de este dataset (entre 65 y 100 por
clase), y por eso probé augmentation, regularización y transfer learning.

Para escala de grises habría que cargar 1 canal (.convert("L")), ajustar el Normalize a un
canal y poner el primer Conv2d(1, 64, ...) en vez de Conv2d(3, ...).

## 7. Regularización

### Teoría

La regularización es cualquier técnica que sacrifica un poco de ajuste en train a cambio de
mejor generalización (penalizar pesos grandes, meter ruido, simplificar). El objetivo es
achicar la brecha entre train y val.

Dropout vs L2 (weight decay): Dropout apaga neuronas al azar en cada paso, lo que evita que la
red dependa de combinaciones puntuales de unidades (parecido a un ensemble). L2 le suma a la
loss una penalización proporcional al cuadrado de los pesos, empujándolos a ser chicos. Una
mete ruido, la otra limita la magnitud de los parámetros; se pueden combinar.

BatchNorm normaliza las activaciones de cada capa por batch (las centra y escala) y después
aplica un gamma y un beta aprendibles. Estabiliza porque mantiene las distribuciones más
controladas capa a capa, reduce la sensibilidad a la inicialización y al lr, y permite usar lr
más altos. Por eso normalmente acelera la convergencia. Y puede actuar como regularizador
suave, porque las stats por batch meten algo de ruido (parecido a Dropout), así que a veces
hace falta menos Dropout.

En TensorBoard el overfitting se ve cuando la train loss sigue bajando mientras la val loss se
estanca o sube (las curvas se abren), y la train accuracy se va a ~100% mientras la de val se
queda atrás.

### Lo que apliqué

1. Dropout: en `AlexNetMini(dropout=p)`, en el clasificador denso. Grilla {0.0, 0.3, 0.5}.
2. BatchNorm: `AlexNetMini(batchnorm=True/False)`, BatchNorm2d después de cada Conv2d.
3. Weight decay (L2): el parámetro weight_decay del optimizador. Grilla {0, 1e-4}.
4. Data augmentation: los sets none / flips / flips_color / affine (HFlip, VFlip,
   brillo-contraste, y Affine con shift/scale/rotate).
5. Early stopping: en `train_utils.run_experiment`, corta si val_acc no mejora en es_patience
   épocas y se queda con el mejor modelo.

### Resultados

Grilla sobre AlexNetMini (Dropout {0, 0.5} x BatchNorm {on, off} x augmentation {none,
flips_color}, Adam lr=1e-3, early stopping). Promedios de val_accuracy:

| factor | valor | media | máx |
|---|---|---|---|
| augmentation | none / flips_color | 61.2% / 58.5% | 67.7% / 66.1% |
| dropout | 0.0 / 0.5 | 66.1% / 53.5% | 67.7% / 60.6% |
| batchnorm | off / on | 63.2% / 56.5% | 67.7% / 66.9% |

- Dropout 0.5 fue contraproducente (bajó como 12 puntos de promedio). Con una red ya chica y
  entrenamientos cortos con early stopping, apagar la mitad de las neuronas es demasiado y el
  modelo no llega a ajustar. Sin dropout o con poco anduvo mejor.
- BatchNorm tampoco ayudó en esta grilla (bajó como 7 puntos). Con batches y dataset chicos
  las stats por batch salen ruidosas. La peor combinación de todas fue dropout 0.5 + BN +
  augmentation (43%), o sea demasiada regularización junta.
- La data augmentation no cambió mucho el val_accuracy, pero achicó la brecha val→test: la
  mejor config con flips_color igualó el mejor test (67.7%) casi sin caída, mientras que sin
  augmentation el mejor val (67.7%) caía a 61.4% en test. Así que sirvió para generalizar.

## 8. Inicialización de Parámetros

### Teoría

La inicialización importa porque marca el punto de partida y la escala inicial de las
activaciones y los gradientes. Una mala init puede hacer que los gradientes se desvanezcan o
exploten desde el arranque y la red no aprenda; una buena mantiene las señales en una escala
razonable capa a capa.

Si todos los pesos arrancan iguales se rompe la simetría: todas las neuronas de una capa
reciben el mismo gradiente y aprenden lo mismo, así que la capa se comporta como una sola
neurona. Por eso se inicializan al azar (los bias sí pueden ir en cero).

Xavier vs He: las dos escalan la varianza inicial según fan-in/fan-out. Xavier es para
activaciones simétricas y saturantes (tanh/sigmoid); He usa el doble de varianza porque ReLU
pone a cero la mitad de las activaciones, y esa corrección compensa esa pérdida. Por eso con
ReLU se usa He.

Las capas que requieren init explícita son las que tienen pesos (Conv2d, Linear). Las que no
tienen parámetros (ReLU, MaxPool, Flatten, Dropout) no. BatchNorm tiene gamma y beta pero ya
vienen con una init sensata (1 y 0).

### Lo que apliqué

`AlexNetMini.init_weights(init="he"|"xavier"|"uniform")` inicializa las Conv2d/Linear (He por
defecto, que es la recomendada para ReLU) y pone los bias en cero; en BatchNorm deja gamma=1 y
beta=0. En la grilla usé init="he".

## 9. Transfer learning (bonus)

La idea es reutilizar una red ya entrenada en ImageNet (millones de imágenes) y adaptarla a
nuestras 9 clases. Con tan pocos datos, partir de features ya aprendidas (bordes, texturas) es
mucho mejor que aprenderlas de cero.

Probé las dos estrategias (notebook 3 y `run_transfer.py`):

- Feature extraction: congelo el backbone de resnet18 y entreno solo una cabeza lineal nueva
  de 9 salidas. Quedan muy pocos parámetros entrenables, así que es robusto con pocos datos.
- Fine-tuning: descongelo toda la red y la ajusto con lr chico (1e-4) para especializar las
  features al dominio dermatológico.

Un detalle importante: hay que usar la normalización de ImageNet (la misma que ya venía
usando), porque la red espera esa distribución de entrada.

Resultados:

| modo | val_acc | test_acc | test macro-F1 | params entrenables |
|---|---|---|---|---|
| feature extraction | 70.9% | 81.1% | 0.82 | 4.617 |
| fine-tuning | 77.9% | 85.8% | 0.87 | 11.2M |

Feature extraction ya llega a 81% de test entrenando solo 4.617 parámetros (la cabeza), más
que la mejor CNN desde cero (67.7%). Fine-tuning es el mejor modelo del TP: 85.8% de test y
0.87 de macro-F1, unos 18 puntos arriba de la CNN simple. La conclusión es que con un dataset
chico transfer learning es lo más efectivo para maximizar accuracy.
