# Respuestas – TP Clasificación de imágenes (MLP / CNN con PyTorch)

> Notas de trabajo sobre el dataset de lesiones de piel (9 clases). Las respuestas
> de las secciones "prácticas" describen lo que se observa típicamente; conviene
> contrastarlas con los runs reales en MLflow/TensorBoard antes de entregar.

---

## 1. Dataset y Preprocesamiento

**¿Por qué es necesario redimensionar las imágenes a un tamaño fijo para una MLP?**
Porque la MLP empieza con un `Flatten()` y la primera capa `Linear` tiene un número
de entradas fijo (`input_size`). Ese número se define al construir la red, así que
todas las imágenes tienen que aportar exactamente la misma cantidad de píxeles. Si
entraran imágenes de distinta resolución, el vector aplanado tendría tamaños distintos
y la multiplicación con la matriz de pesos no cerraría. Una CNN tolera más variación
porque comparte pesos espacialmente, pero igual necesitamos tamaño fijo para poder
armar batches en tensores rectangulares.

**¿Qué ventajas ofrece Albumentations frente a `torchvision.transforms`?**
Es bastante más rápida (gran parte está implementada sobre OpenCV/NumPy y vectorizada),
y trae transformaciones más ricas, sobre todo las espaciales tipo `ShiftScaleRotate`,
`ElasticTransform`, etc. La ventaja más fuerte aparece en detección/segmentación, donde
aplica la misma transformación a la imagen, las máscaras, las cajas y los keypoints de
forma consistente. Acá la usamos básicamente por velocidad y por tener una API cómoda
con `A.Compose`.

**¿Qué hace `A.Normalize()`? ¿Por qué es importante antes de entrenar?**
Lleva los píxeles a una escala estandarizada: resta una media y divide por un desvío
por canal (por defecto usa los valores de ImageNet, mean≈(0.485,0.456,0.406),
std≈(0.229,0.224,0.225), dividiendo antes por 255). Importa porque deja las entradas
centradas en ~0 y con varianza parecida, lo que hace que los gradientes tengan
magnitudes más homogéneas, el optimizador converja más rápido y más estable, y que
ningún canal domine solo por estar en otra escala.

**¿Por qué convertimos a `ToTensorV2()` al final del pipeline?**
Porque hasta ese punto la imagen es un array de NumPy en formato HWC (alto, ancho,
canales). `ToTensorV2()` la pasa a un tensor de PyTorch y reordena a CHW (canales
primero), que es el layout que esperan las capas de Torch. Va al final, después de
`Normalize()`, para que las operaciones numéricas (que esperan NumPy/float) ya estén
hechas y solo quede entregar el tensor listo para la red.

---

## 2. Arquitectura del Modelo

**¿Por qué usamos una MLP acá en vez de una CNN? ¿Qué limitaciones tiene?**
La MLP es el modelo "de baseline": simple, rápida de entender y de entrenar, sirve para
tener un punto de comparación. Su limitación principal es que al aplanar la imagen pierde
toda la estructura espacial: un píxel y su vecino quedan como dos entradas independientes,
así que la red no aprovecha que las cosas cercanas están correlacionadas. Además no es
invariante a traslaciones (un lunar corrido unos píxeles le parece otra cosa) y la primera
capa tiene muchísimos parámetros (input_size × 512), lo que la hace propensa a overfitting.

**¿Qué hace la capa `Flatten()`?**
Toma el tensor de la imagen `(batch, 3, H, W)` y lo estira a un vector
`(batch, 3*H*W)`, para que pueda entrar a la primera capa `Linear`. Conserva la dimensión
de batch y colapsa el resto.

**¿Qué activación se usó? ¿Por qué no Sigmoid o Tanh?**
Se usó `ReLU`. No usamos Sigmoid/Tanh principalmente por el problema de gradientes que
se desvanecen: esas funciones se saturan en los extremos y su derivada tiende a cero, lo
que frena el aprendizaje en redes con varias capas. ReLU no se satura para valores
positivos, es barata de calcular y suele converger más rápido.

**¿Qué parámetro habría que cambiar si aumentamos el tamaño de entrada?**
El `input_size` de la MLP, que define las entradas de la primera capa `Linear`. En el
código es `input_size = lado*lado*3`. Si pasás de 64×64 a 128×128, hay que recalcularlo a
`128*128*3`; si no, no coinciden las dimensiones. En la CNN no hace falta tocar las
convoluciones, pero sí el `Linear` final, porque depende de `(input_size//4)**2*32`.

---

## 3. Entrenamiento y Optimización

**¿Qué hace `optimizer.zero_grad()`?**
Pone en cero los gradientes acumulados de los parámetros. PyTorch por defecto **acumula**
gradientes en cada `backward()`, así que si no los reseteás al inicio de cada iteración,
se irían sumando los del batch anterior y el paso de optimización quedaría mal.

**¿Por qué `CrossEntropyLoss()` en este caso?**
Porque es clasificación multiclase con clases mutuamente excluyentes (cada imagen es de
una sola clase). `CrossEntropyLoss` ya combina internamente `LogSoftmax` + `NLLLoss`, así
que recibe los logits crudos de la red (no hay que aplicar softmax a mano) y los labels
como enteros, que es justo lo que devuelve el `LabelEncoder`.

**¿Cómo afecta el `batch_size` al entrenamiento?**
Un batch grande da una estimación del gradiente más estable y aprovecha mejor la GPU, pero
usa más memoria y a veces generaliza algo peor (tiende a mínimos más "filosos"). Un batch
chico mete más ruido en el gradiente —que a veces ayuda a escapar de mínimos malos y actúa
como regularizador suave— pero es más lento por época y más inestable. También interactúa
con el learning rate: batches más grandes suelen tolerar (y a veces pedir) lr más alto.

**¿Qué pasaría si no usamos `model.eval()` en validación?**
Capas como `Dropout` y `BatchNorm` se comportan distinto en train y en eval. Sin
`eval()`, Dropout seguiría apagando neuronas al azar y BatchNorm seguiría usando las
estadísticas del batch actual en vez de las acumuladas. Resultado: la validación daría
ruidosa e inconsistente, y no estaríamos midiendo el modelo "real" de inferencia.

---

## 4. Validación y Evaluación

**¿Qué significa 70% en validación pero 90% en entrenamiento?**
Es la firma típica del **overfitting**: el modelo memorizó el set de entrenamiento pero no
generaliza bien a datos nuevos. Esa brecha de ~20 puntos indica que conviene regularizar
(dropout, weight decay, data augmentation), simplificar el modelo o conseguir más datos.

**¿Qué métricas pueden ser más relevantes que accuracy en un problema real?**
Cuando las clases están desbalanceadas —muy común en lesiones de piel— la accuracy
engaña, porque podés acertar mucho prediciendo siempre la clase mayoritaria. Son más
útiles precision, recall y F1 por clase (y promediados macro, que pesa igual a todas),
el AUC-ROC, y en un contexto médico especialmente el **recall de las clases malignas**:
un falso negativo (no detectar algo grave) es mucho más costoso que un falso positivo.

**¿Qué nos da la matriz de confusión que no da la accuracy?**
Muestra el detalle de *con qué* se confunde cada clase, no solo cuánto acertás en total.
Permite ver qué pares de clases se mezclan (por ejemplo dos lesiones visualmente parecidas),
detectar clases que nunca se predicen, y distinguir entre errores "simétricos" o sesgados
hacia una categoría. La accuracy resume todo eso en un solo número y esconde esa estructura.

**¿Qué representan precision, recall y f1-score?**
*Precision* = de todo lo que predije como clase X, qué fracción era realmente X (mide falsos
positivos). *Recall* = de todos los que realmente eran X, cuántos detecté (mide falsos
negativos). *F1* = media armónica de las dos; es alta solo cuando ambas son altas, así que
sirve como resumen balanceado, sobre todo con clases desbalanceadas.

---

## 5. TensorBoard y Logging

**¿Qué ventajas tiene usar TensorBoard durante el entrenamiento?**
Permite ver las curvas de loss/accuracy en tiempo real mientras entrena, detectar
overfitting o divergencia temprano sin esperar a que termine, comparar experimentos en el
mismo gráfico, e inspeccionar imágenes, histogramas de pesos y la matriz de confusión, todo
en una misma interfaz.

**¿Diferencias entre `add_scalar`, `add_image` y `add_text`?**
`add_scalar` loguea un número por paso y arma curvas (loss, accuracy). `add_image` guarda
una imagen o grilla de imágenes (los batches de validación, la matriz de confusión como
figura). `add_text` guarda texto, que en el código se usa para el classification report.

**¿Por qué es útil guardar las imágenes de validación en TensorBoard?**
Para control de calidad visual: confirmar que la normalización y el augmentation no
rompieron las imágenes, ver qué entra realmente a la red, y poder relacionar errores del
modelo con cómo se ven los ejemplos. Es un chequeo de sanidad muy barato.

**¿Cómo se comparan distintos experimentos en TensorBoard?**
Cada experimento se loguea en su propio subdirectorio dentro de `runs/`. Apuntando
`--logdir` a la carpeta padre, TensorBoard superpone todos los runs en los mismos gráficos
con colores distintos y se pueden filtrar/activar desde el panel lateral. (En este TP además
está MLflow, que cumple un rol parecido para comparar hiperparámetros entre runs.)

---

## 6. Generalización y Transferencia

**¿Qué cambios harían falta para un dataset con 100 clases?**
Lo mínimo es poner `num_classes=100` en la última capa (la cantidad de clases se infiere
del dataset, así que con datos nuevos sale solo). Pero con 100 clases conviene además
agrandar el modelo o pasar a una CNN/transfer learning, asegurar suficientes ejemplos por
clase, y mirar métricas macro y top-k en vez de solo accuracy, porque el problema es bastante
más difícil.

**¿Por qué una CNN suele ser mejor que una MLP para imágenes?**
Porque explota la estructura espacial: los filtros convolucionales detectan patrones locales
(bordes, texturas) y los comparten en toda la imagen (*weight sharing*), lo que da
invariancia a traslaciones y muchísimos menos parámetros que una MLP equivalente. Al apilar
capas, arma una jerarquía de features de simple a complejo, que es justo lo que conviene para
imágenes.

**¿Qué problema hay con muy pocas imágenes por clase?**
Overfitting fuerte: el modelo memoriza esos pocos ejemplos y no generaliza. Además las
métricas se vuelven muy ruidosas (poca muestra de validación) y, si el desbalance es grande,
las clases chicas casi no se aprenden. Se mitiga con data augmentation, transfer learning y
regularización.

**¿Cómo adaptar el pipeline a escala de grises?**
Cargar las imágenes en 1 canal en vez de 3 (en el `Dataset`, `.convert("L")` en lugar de
`"RGB"`), ajustar `A.Normalize()` a un solo canal, y cambiar las entradas del modelo: en la
MLP `input_size = lado*lado*1`, y en la CNN el primer `Conv2d(1, 16, ...)` en vez de
`Conv2d(3, 16, ...)`.

---

## 7. Regularización

### Teóricas

**¿Qué es la regularización?**
Es cualquier técnica que sacrifica un poco de ajuste sobre el entrenamiento a cambio de mejor
generalización, normalmente limitando la "libertad" efectiva del modelo (penalizando pesos
grandes, agregando ruido, simplificando). El objetivo es achicar la brecha entre train y
validación.

**¿Diferencia entre Dropout y L2 (weight decay)?**
Dropout apaga neuronas al azar en cada paso de entrenamiento, lo que evita que la red dependa
de combinaciones puntuales de unidades (se parece a entrenar un ensemble). L2 / weight decay
agrega a la loss una penalización proporcional al cuadrado de los pesos, empujándolos a ser
chicos y la función a ser más suave. Una mete ruido estructural, la otra restringe la magnitud
de los parámetros; se pueden combinar.

**¿Qué es BatchNorm y cómo estabiliza el entrenamiento?**
Normaliza las activaciones de cada capa por batch (las centra y escala) y después aplica dos
parámetros aprendibles (gamma y beta). Estabiliza porque mantiene las distribuciones de
activaciones más controladas capa a capa, reduce la sensibilidad a la inicialización y al
learning rate, y permite usar lr más altos.

**¿Cómo se relaciona BatchNorm con la velocidad de convergencia?**
Suele acelerarla: al mantener las activaciones en un rango sano evita gradientes que se
desvanecen o explotan, suaviza el paisaje de optimización y tolera lr mayores, así que se
necesitan menos épocas para llegar a una buena loss.

**¿Puede BatchNorm actuar como regularizador? ¿Por qué?**
Sí, levemente. Como las estadísticas se calculan por batch, introduce algo de ruido
dependiente de qué muestras cayeron juntas, parecido en espíritu a Dropout. Por eso a veces,
con BatchNorm, hace falta menos Dropout.

**¿Qué efectos visuales de overfitting se ven en TensorBoard?**
La curva de train loss sigue bajando mientras la de validación se estanca o empieza a subir
(las dos curvas se "abren"). En accuracy, la de entrenamiento sube hacia ~100% y la de
validación se queda atrás. Esa divergencia creciente es la señal clásica.

**¿Cómo ayuda la regularización a generalizar?**
Impide que el modelo se ajuste al ruido y a detalles específicos del set de entrenamiento, y
lo empuja hacia soluciones más simples/suaves que tienden a funcionar también en datos nuevos.
En la práctica achica la brecha train-validación.

### Actividades de modificación (código)

> Todas estas modificaciones están aplicadas en el `helper.py` actualizado que va junto a
> este documento. Acá quedan los fragmentos clave por si hay que mostrarlos.

**1. Dropout en la MLP** — ya está en el `MLPClassifier` (parámetro `dropout`):

```python
self.model = nn.Sequential(
    nn.Flatten(),
    nn.Linear(input_size, 512),
    nn.Dropout(dropout),
    nn.ReLU(),
    nn.Linear(512, 128),
    nn.Dropout(dropout),
    nn.ReLU(),
    nn.Linear(128, num_classes)
)
```
Comparar con `dropout=0.0` vs `dropout=0.5`: con dropout la brecha train/val baja.

**2. Batch Normalization** — usar la clase nueva `MLPClassifierBN`:

```python
nn.Linear(input_size, 512),
nn.BatchNorm1d(512),
nn.ReLU(),
nn.Dropout(dropout),
nn.Linear(512, 256),
nn.BatchNorm1d(256),
nn.ReLU(),
nn.Dropout(dropout),
nn.Linear(256, num_classes)
```
(En CNN sería `nn.BatchNorm2d(canales)` después de cada `Conv2d`.)

**3. Weight Decay (L2)** — al crear el optimizador:

```python
optimizer = torch.optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-4)
```

**4. Data augmentation** — ya se usa en la búsqueda de HP (`HorizontalFlip`,
`VerticalFlip`, `RandomBrightnessContrast`). Para reforzar se puede sumar:

```python
A.ShiftScaleRotate(shift_limit=0.05, scale_limit=0.1, rotate_limit=15, p=0.5)
```

**5. Early Stopping** — ya implementado en los notebooks 2 y 3 con `es_patience`: se guarda
el mejor modelo por `val_acc` y se corta si pasaron `es_patience` épocas sin mejora.

### Prácticas (resultados de la búsqueda de HP)

Corrimos las búsquedas de hiperparámetros de los notebooks 2 (MLP) y 3 (CNN) y registramos
todos los runs en MLflow (64 corridas terminadas en total). Referencia: el azar para 9
clases es ~11% de accuracy y `val_loss ≈ ln(9) ≈ 2.20`. Mejores runs de la **MLP**,
ordenados por accuracy de validación:

| val_acc | val_loss | lr     | optim | dropout | HFlip | VFlip | RBContrast |
|---------|----------|--------|-------|---------|-------|-------|------------|
| **67.4%** | 1.110  | 0.001  | Adam  | 0.0     | 0.0   | 0.0   | 0.0        |
| 65.7%   | 0.999    | 0.0001 | Adam  | 0.3     | 0.0   | 0.5   | 0.5        |
| 64.1%   | 1.024    | 0.01   | SGD   | 0.1     | 0.0   | 0.0   | 0.0        |
| 62.4%   | 1.051    | 0.001  | Adam  | 0.3     | 0.0   | 0.0   | 0.0        |
| 59.7%   | 0.994    | 0.01   | SGD   | 0.0     | 0.0   | 0.5   | 0.5        |

- **¿Qué combinación dio mejores resultados?** La mejor MLP usó **Adam con lr=1e-3, sin
  dropout y sin augmentation**, llegando a **67.4% de val_accuracy** (train 83.5%). Varias
  configuraciones con dropout 0.1–0.3 quedaron muy cerca (62–66%), así que en la práctica el
  factor decisivo fue el optimizador y el learning rate más que la regularización.
- **¿Qué efecto tuvo el dropout?** Acotado. El mejor modelo no usó dropout, pero modelos con
  dropout 0.3 quedaron a pocos puntos. Con entrenamientos cortos + early stopping el modelo
  no sobreajusta tanto como para que el dropout sea determinante; sí ayuda a achicar la
  brecha train/val (el mejor sin dropout tenía 83.5% train vs 67.4% val).
- **¿Qué pesó más?** El **learning rate y el optimizador**. lr=1e-3 con Adam dio lo mejor;
  lr=1e-4 con Adam tendía a no converger del todo y lr=1e-2 era más inestable. La data
  augmentation (flips/contraste) ayudó en algunos casos pero no fue el factor dominante.
- **BatchNorm e inicialización (He/Xavier):** no formaron parte de esta búsqueda (la grilla
  varió lr, optimizador, flips, contraste y dropout). El `helper.py` actualizado ya trae
  `MLPClassifierBN` e `init_weights` para probarlas como extensión opcional; lo esperable es
  que BatchNorm dé curvas más suaves y convergencia más rápida, y que He acelere la
  convergencia frente a una inicialización uniforme mal escalada.

#### Comparación CNN vs MLP (resultados reales)

| modelo | mejor val_acc | val_acc promedio | mejor val_loss | parámetros |
|--------|---------------|------------------|----------------|------------|
| MLP    | 67.4%         | 45.6%            | 0.99           | 1.640.201  |
| CNN    | 66.9%         | 38.2%            | 1.00           | **268.521** |

La conclusión más interesante: **ambos modelos llegaron a una accuracy de validación casi
idéntica (~67%), pero la CNN lo hizo con ~6× menos parámetros** (268k contra 1,64M de la
MLP). Esto ilustra la ventaja estructural de la CNN: gracias al weight sharing logra el mismo
rendimiento con muchísima menos capacidad. La mejor CNN (Adam, lr=1e-3, dropout 0.2) alcanzó
66.9% de validación con 91% de entrenamiento, o sea sobreajustó más fuerte que la MLP — algo
esperable porque las convoluciones aprenden patrones más expresivos y, en un dataset chico,
memorizan más el train. Con más datos o más regularización la CNN debería despegarse de la
MLP, que es lo que normalmente pasa en datasets de imágenes grandes.

---

## 8. Inicialización de Parámetros

### Teóricas

**¿Por qué importa la inicialización de pesos?**
Porque marca el punto de partida de la optimización y la escala inicial de las activaciones y
gradientes. Una mala inicialización puede hacer que los gradientes se desvanezcan o exploten
desde el arranque y que la red no aprenda (o diverja). Una buena mantiene las señales en una
escala razonable a través de las capas.

**¿Qué pasa si todos los pesos arrancan con el mismo valor?**
Se rompe la **simetría**: todas las neuronas de una capa reciben el mismo gradiente y se
actualizan igual, así que aprenden exactamente lo mismo y la capa se comporta como si tuviera
una sola neurona. Por eso los pesos se inicializan al azar (los bias sí pueden ir en cero).

**¿Diferencia entre Xavier (Glorot) y He?**
Ambas escalan la varianza inicial según la cantidad de entradas/salidas para mantener la señal
estable. Xavier está pensada para activaciones simétricas y saturantes tipo tanh/sigmoid. He
usa una varianza mayor (factor 2) porque ReLU pone a cero la mitad de las activaciones; esa
corrección compensa esa pérdida.

**¿Por qué con ReLU se usa He?**
Porque ReLU anula los valores negativos, reduciendo a la mitad la varianza que pasa hacia
adelante. He inicializa con el doble de varianza justamente para compensar eso y evitar que la
señal se apague capa a capa.

**¿Qué capas requieren inicialización explícita y cuáles no?**
Las que tienen pesos aprendibles —`Linear`, `Conv2d`— son las que conviene inicializar
explícitamente. Las que no tienen parámetros —`ReLU`, `MaxPool2d`, `Flatten`, `Dropout`— no
requieren nada. BatchNorm tiene parámetros (gamma/beta) pero ya vienen con una inicialización
estándar sensata (1 y 0), así que normalmente no se tocan.

### Actividades (código)

**1. Método `init_weights` en el modelo** (incluido en el `helper.py` actualizado):

```python
def init_weights(self):
    for m in self.modules():
        if isinstance(m, nn.Linear):
            nn.init.kaiming_normal_(m.weight, nonlinearity='relu')
            nn.init.zeros_(m.bias)
```

**2. Probar distintas estrategias** — cambiando la línea del peso:

```python
nn.init.xavier_uniform_(m.weight)   # Xavier / Glorot
nn.init.kaiming_normal_(m.weight)   # He
nn.init.uniform_(m.weight, -0.1, 0.1)  # uniforme
```

**3. Visualizar pesos en TensorBoard** — agregar en el loop de entrenamiento:

```python
for name, param in model.named_parameters():
    writer.add_histogram(name, param, epoch)
```

### Prácticas (contrastar con tus runs)

- **¿Diferencias en convergencia según la inicialización?** Lo esperable: con He la red ReLU
  converge más rápido y parejo; con uniforme mal escalada arranca más lento o se estanca.
- **¿Alguna provocó inestabilidad/NaNs?** Una inicialización con varianza muy grande (uniforme
  ancha) puede disparar la loss; reportar si pasó.
- **¿Impacto sobre validación?** Suele afectar más la velocidad de convergencia que el techo
  final, pero una mala init puede dejar el modelo en una solución peor.
- **¿Por qué el bias arranca en cero?** Porque no genera el problema de simetría (la asimetría
  ya la dan los pesos aleatorios) y es un punto de partida neutro que funciona bien en la
  práctica.
