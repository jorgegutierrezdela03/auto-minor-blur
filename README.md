# Auto Minor Blur

Proyecto de vision artificial que estudia como detectar automaticamente a menores de edad en imagenes y video para aplicarles anonimizacion mediante desenfoque.

El repositorio incluye la preparacion del conjunto FairFace, el entrenamiento de varios clasificadores de edad y su evaluacion sobre un conjunto de validacion independiente. Los experimentos se realizaron en el notebook [`notebooks/models.ipynb`](notebooks/models.ipynb) y los resultados se validaron en [`notebooks/validation.ipynb`](notebooks/validation.ipynb).

## Objetivo

Clasificar cada rostro como `minor` o `adult`, considerando menores las edades originales `0-2`, `3-9` y `10-19`. Cuando se detecta un menor, el sistema puede utilizar su zona facial para aplicar desenfoque o otro proceso de anonimizacion.

## Dataset

Se utiliza el dataset [FairFace](https://huggingface.co/datasets/HuggingFaceM4/FairFace), version `1.25`.

- 86.744 muestras de entrenamiento.
- 10.954 muestras originales en validacion, repartidas en partes iguales para validacion y test.
- 5.477 muestras disponibles para los resultados de `validation.ipynb`.
- Etiqueta binaria `minor` para los grupos `0-2`, `3-9` y `10-19`.
- Etiqueta `adult` para los restantes grupos de edad.

Distribucion del entrenamiento:

| Clase | Muestras | Porcentaje |
|---|---:|---:|
| Adult | 65.441 | 75,44% |
| Minor | 21.303 | 24,56% |

Las imagenes se redimensionan primero a `256 px`, se aumentan con transformaciones durante el entrenamiento y se adaptan a `224 px` para la red. El incremento incluye cambios de escala, rotacion de hasta 15 grados y volteo horizontal, y se aplica normalizacion con las estadisticas de ImageNet.

## Modelos entrenados

Todos los modelos principales utilizan EfficientNet-B0 como backbone y FastAI sobre PyTorch con precision FP16. Se usa semilla `42`, batch size `128` y dos fases de entrenamiento:

1. Entrenamiento de la cabeza de clasificacion durante dos etapas con `lr=2.09e-3`.
2. Descongelacion del backbone y ajuste fino durante diez etapas.

### Resumen

| Identificador | Notebook | Estrategia | Archivo publicado |
|---|---|---|---|
| `cv_menores` | learn2 | Clasificacion binaria base con fine-tuning EfficientNet-B0 | `baseline_effb0_completo.pkl` |
| `cv_menores2` | learn3 | Clasificacion binaria con nuevo ajuste fino y pesos de clase `1.0/1.5` | `learn3_lr_alto_completo.pkl` |
| `cv_menores_mc` | learn4 | Clasificacion de nueve grupos de edad; P(minor) suma las probabilidades de los tres grupos menores | `learn4_multiclase_completo.pkl` |
| `cv_menores_mc_bin` | learn5 | Backbone multiclase reutilizado con una cabeza binaria nueva y pesos de clase `1.0/1.2` | `learn5_bin_desde_mc.pkl` |

### learn2: modelo binario base

Se cargo desde Hugging Face el modelo `baseline_effb0_completo.pkl`, entrenado con EfficientNet-B0 y adaptado a la clasificacion binaria `adult/minor`.

### learn3: ajuste fino binario

Se entreno un nuevo clasificador binario con:

- Backbone EfficientNet-B0.
- `CrossEntropyLossFlat` con pesos de clase `adult=1.0` y `minor=1.5`.
- Learning rate para la cabeza de `2.09e-3`.
- Learning rate del backbone en el rango `(1e-5, 1e-4)`.
- Guardado del mejor modelo segun `valid_loss`.

### learn4: clasificador multiclase

En vez de clasificar directamente adultos y menores, el modelo predice los nueve grupos de edad originales de FairFace:

- `0-2`
- `3-9`
- `10-19`
- `20-29`
- `30-39`
- `40-49`
- `50-59`
- `60-69`
- `70+`

La probabilidad binaria de ser menor se calcula como la suma de las probabilidades de las tres primeras clases. Para este modelo se utiliza `CrossEntropyLossFlat` y metricas macro de accuracy, precision, recall y F1.

### learn5: transferencia multiclase a binario

Se carga el modelo multiclase learn4 y se reemplaza su ultima capa lineal por una capa binaria con dos clases. El backbone conserva el aprendizaje obtenido en el problema multiclase y se entrena nuevamente con:

- Pesos de clase `adult=1.0` y `minor=1.2`.
- Learning rate para la cabeza de `2.09e-3`.
- Learning rate del backbone en el rango `(5e-6, 8e-5)`.
- Dos etapas de cabeza congelada y diez etapas con el backbone descongelado.

## Evaluacion

La notebook de evaluacion descarga las probabilidades ya generadas desde Hugging Face y calcula las metricas sin cargar los pesos ni utilizar GPU. Se evaluaron 5.477 muestras de validacion.

Los resultados globales con umbral `0.5` fueron:

| Modelo | PR-AUC | Accuracy | Recall minor | Precision minor | F1 minor | AUC frontera 10-19 vs 20-29 |
|---|---:|---:|---:|---:|---:|---:|
| `cv_menores` | 0.8619 | 0.8967 | 0.7083 | 0.8530 | 0.7740 | 0.7770 |
| `cv_menores2` | 0.9027 | 0.9114 | 0.7953 | 0.8415 | 0.8177 | 0.8198 |
| `cv_menores_mc` | 0.9051 | 0.9160 | 0.7529 | 0.8941 | 0.8175 | 0.8221 |
| `cv_menores_mc_bin` | 0.9148 | 0.9208 | 0.7961 | 0.8754 | 0.8338 | 0.8355 |

El mejor resultado global en las cuatro metricas principales y la mejor separacion entre `10-19` y `20-29` lo obtuvo `cv_menores_mc_bin`, el modelo binario entrenado desde el backbone multiclase.

## Umbrales de decision

La notebook calcula umbrales orientados a objetivos de recall entre `80%` y `95%`. Los umbrales quedan fijados con validacion y se guardan para usar exactamente los mismos valores en test.

| Modelo | recall 80 | recall 82.5 | recall 85 | recall 87.5 | recall 90 | recall 92.5 | recall 95 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `cv_menores` | 0.308972 | 0.251556 | 0.211335 | 0.163445 | 0.126515 | 0.098599 | 0.065247 |
| `cv_menores2` | 0.490053 | 0.420124 | 0.347316 | 0.269518 | 0.197948 | 0.119614 | 0.084078 |
| `cv_menores_mc` | 0.381236 | 0.309383 | 0.246053 | 0.202575 | 0.147007 | 0.107343 | 0.070445 |
| `cv_menores_mc_bin` | 0.489381 | 0.414040 | 0.315894 | 0.237620 | 0.171546 | 0.125762 | 0.078572 |

El archivo [`outputs/eval_valid/thresholds_valid.json`](outputs/eval_valid/thresholds_valid.json) contiene todos los umbrales completos. El resto de tablas y rankings generados se encuentra en [`outputs/eval_valid/`](outputs/eval_valid/).

## Artefactos generados

- Probabilidades y etiquetas de validacion y test en Hugging Face.
- Modelos exportados como Learner `.pkl`.
- Rankings por edad y grupo.
- Metricas globales, por punto y por tramos.
- Graficos de precision-recall, curvas ROC y distribucion de probabilidades.
- Umbrales calculados con validacion.

No se deben recalcular los umbrales con el conjunto de test: `validation.ipynb` los fija a partir de validacion y `test` debe reservarse para la evaluacion final.

## Instalacion

La aplicacion de entrenamiento y experimentacion requiere Python y las dependencias indicadas en [`requirements.txt`](requirements.txt).

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## Aplicacion de anonimización

La aplicacion procesa imagenes y videos desde la linea de comandos. Por defecto
usa el clasificador `cv_menores_mc_bin` (`learn5_bin_desde_mc.pkl`) y descarga
los pesos necesarios de Hugging Face la primera vez.

En Windows, durante la inferencia se deshabilitan los descargadores de datasets
de FastAI (no los usa esta aplicación); la descarga del modelo desde Hugging Face
se mantiene. Los paths guardados en el Learner se cargan como rutas portables,
aunque el modelo se haya exportado en Linux.

```bash
python app.py assets/video_facil.mp4
python app.py foto.jpg --output foto_anonimizada.jpg
```

Para inspeccionar el proceso sin pixelar, genera un video anotado y un CSV:

```bash
python app.py assets/video_facil.mp4 --audit --detection-interval 1 --drop-audio
```

El video de auditoria muestra la caja facial (color por decision final) y el recorte
ampliado que recibe el clasificador. Sobre cada cara aparecen el ID, la ultima
probabilidad inferida, la media acumulada del track, los votos `P >= umbral`,
la confianza YOLO, el control de calidad y el solapamiento con otras caras.
Rojo significa decision de anonimizar por votos, verde track adulto con muestras suficientes,
naranja track incierto o corto sin voto y amarillo el
recorte de contexto usado por el clasificador. Los valores que no se recalculan
en el fotograma actual muestran hace cuantos fotogramas se obtuvieron.
La decision final usa el video completo; la probabilidad y sus medias/votos
reflejan solo las inferencias acumuladas hasta ese fotograma.
El CSV registra tambien los fotogramas sin detecciones y aquellos donde se
omitio la deteccion; incluye cajas, padding recortado por el borde, nitidez,
motivo de la decision y metricas por inferencia. Se puede indicar otra ruta con
`--audit-csv`. Guarda ademas el nombre del modelo (`--model-label`) y la
configuracion de deteccion/clasificacion, para poder comparar ejecuciones.

Para investigar caras que el detector no encuentra, `--detection-interval 1`
fuerza la deteccion en cada fotograma y `--detector-confidence` permite ajustar
la confianza minima (por ejemplo, probar `0.15`). La confianza y el solapamiento ayudan a localizar
detecciones debiles o ambiguas, pero no determinan por si solos si una cara esta
girada. El pipeline actual no estima pose ni landmarks; la relacion de aspecto y
la nitidez son solo indicios adicionales.

En videos, el análisis se hace en dos pasadas: se detectan caras cada 5
fotogramas, se asignan IDs temporales por proximidad y solapamiento, y se
clasifica cada track cada 15 fotogramas. Una inferencia vota por "menor" si
`P(minor) >= --threshold` (por defecto `0.155624`, recall 90% recalculado para recortes YOLO). Para tracks con al menos
`--short-track-inference-limit` inferencias validas (por defecto 3), se pixelan
si el porcentaje de votos de menor alcanza `--track-vote-percent` (por defecto
10%). Si hay menos inferencias, basta un voto para pixelar el track; sin votos
se conserva, salvo que la calidad impida clasificarlo, en cuyo caso se anonimiza
por precaucion. La media de probabilidades se guarda para analizar, pero no
decide el pixelado. Cuando un track se marca, sus cajas se pixelan desde su
primera deteccion. Las cajas entre detecciones se interpolan.

El recorte de clasificación usa padding `0.5` por lado sobre la caja de YOLO.
Se eligió en la validación de FairFace pasando YOLO por las 5.477 imágenes y
comparando paddings de 0 a 1.25: 0.5 dio la mejor PR-AUC (0.909, frente a 0.817
con 1.25). Además, el clasificador promedia la predicción de la cara y de su
reflejo horizontal (TTA, PR-AUC 0.912; se desactiva con `--no-tta`). CLAHE se
probó y empeoró los resultados (PR-AUC 0.884), por lo que no se usa. No realiza la alineación facial de `dlib.get_face_chip`
porque el detector actual solo proporciona cajas, no landmarks. El pixelado se
aplica a la caja facial original, no al recorte ampliado usado para clasificar.

El umbral por inferencia se puede cambiar con `--threshold`; si se omite se
conserva el umbral recall-90 configurado en el clasificador. El porcentaje de
votos y el limite de inferencias para tracks cortos se pueden ajustar con
`--track-vote-percent` y `--short-track-inference-limit`, por ejemplo
`--track-vote-percent 20 --short-track-inference-limit 4`.
También se pueden cambiar `--detection-interval`, `--classification-interval`,
`--max-track-gap`, `--padding`, `--pixel-size` y el dispositivo (`--device cpu`
o `--device cuda`).

Por defecto se conserva el audio del video y se necesita tener **FFmpeg**
instalado y disponible en `PATH`. Si se desea generar el video sin audio, se
puede indicar explícitamente `--drop-audio`.

Para ejecutar el notebook de validacion:

```bash
pip install jupyter
jupyter notebook
```

El notebook de entrenamiento usa Kaggle, Hugging Face, GPU NVIDIA y secretos para el token de Hugging Face.

## Ejecucion de notebooks

1. Abrir [`notebooks/models.ipynb`](notebooks/models.ipynb) en Kaggle.
2. Configurar el secreto `HF_TOKEN` para publicar modelos y probabilidades.
3. Ejecutar el entrenamiento o cargar los modelos publicados.
4. Ejecutar [`notebooks/validation.ipynb`](notebooks/validation.ipynb) para descargar las probabilidades y generar metricas, rankings y umbrales.

## Estructura del repositorio

```text
notebooks/
  models.ipynb       Entrenamiento y exportacion de los modelos
  validation.ipynb   Evaluacion y calculo de umbrales
outputs/
  eval_valid/        Metricas, tablas, rankings y umbrales de validacion
src/
  age_classifier.py  Clasificador de edad
  anonymizer.py      Logica de anonimizacion
  detector.py        Deteccion facial
  pipeline.py        Integracion del flujo
app.py               Archivo de entrada de la aplicacion
requirements.txt
```
