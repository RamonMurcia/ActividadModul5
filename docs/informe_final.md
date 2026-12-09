# Informe final – Predicción de cancelaciones de reservas de hotel

Máster en IA, Cloud Computing y DevOps (PontIA) – Módulo de Machine Learning y Deep Learning.

**Autores:** Ramón Murcia y Javier Santamaría Beaucourt
**Repositorio:** [ActividadModulo5](https://github.com/RamonMurcia/ActividadModul5)

---

## 1. Roles de la pareja


Todas las decisiones del proyecto se han tomado entre los dos. Es verdad que, gracias a la experiencia laboral, cada miembro de la pareja ha aportado más en unos apartados que en otros, pero siempre entendiendo las decisiones de forma conjunta.

## 2. Justificación del problema

Las cancelaciones son uno de los mayores problemas de gestión de ingresos de un hotel: una cancelación de última hora deja una habitación vacía que ya no se puede vender. En este dataset **el 37 % de las reservas originales acaban canceladas** (27,5 % tras quitar duplicados).

Si el hotel puede estimar la probabilidad de cancelación de cada reserva en el momento en que se hace (o mientras está pendiente), puede:

- aplicar overbooking solo en las fechas con muchas reservas de alto riesgo,
- pedir un depósito o una tarifa no reembolsable a las reservas de riesgo,
- contactar al cliente antes de la llegada para confirmar.

Es un problema de **clasificación binaria supervisada**: la variable objetivo `is_canceled` vale 1 si la reserva se canceló y 0 si no. El dataset es adecuado porque tiene muchas observaciones (119.390), la etiqueta es fiable (sale del estado final de la reserva) y las variables describen la reserva tal y como se conoce antes de la llegada (antelación, canal, tipo de cliente, depósito, precio...).

## 3. Análisis exploratorio de datos

El EDA completo está en [`notebooks/01_eda.ipynb`](../notebooks/01_eda.ipynb). Puntos principales y decisiones que se tomaron a partir de ellos:

**Duplicados.** Hay 31.994 filas exactamente duplicadas (27 %). Como el dataset no tiene un identificador de reserva no se puede saber si son errores o reservas distintas con los mismos datos. Se eliminan para que una misma fila no pueda estar a la vez en train y en test (eso inflaría las métricas). Si se eliminaran después de transformar columnas (por ejemplo, después de convertir `agent` a booleano) se borrarían reservas que en realidad eran distintas.

**Variable objetivo** Tras quitar duplicados: 72,5 % no canceladas y 27,5 % canceladas. Desbalanceo moderado, que hace que el accuracy no sea una buena métrica principal. En el futuro se podrían usar técnicas para balancear las clases.

**Variables desconocidas**
- `reservation_status` es la variable objetivo con otro nombre (Canceled / No-Show = 1, Check-Out = 0) y `reservation_status_date` es la fecha en que se actualiza → se eliminan.
- `assigned_room_type`: cuando la habitación asignada es distinta de la reservada solo se cancela el 4,7 % de las reservas (frente al 31,5 %). La habitación se asigna en el check-in, así que a quien cancela nunca se le cambia → se elimina.

**Errores de datos.** Un `adr` negativo, uno de 5.400 € (el siguiente más alto es 510 €) y 166 reservas sin ningún huésped → se eliminan. En total quedan **87.228 reservas**.

**Nulos.** `children` (4) → mediana; `country` (452) → "Desconocido"; `agent` (14 %) y `company` (94 %) → se sustituyen por `tiene_agente` y `tiene_empresa`. Las reservas con agente se cancelan más (30 % vs 13 %) y las de empresa menos (11 % vs 29 %).

**Variables numéricas.** Distribuciones asimétricas con cola larga. Ninguna tiene una correlación lineal fuerte con la cancelación (|r| < 0,2). Las más relacionadas son `lead_time` (las canceladas tienen una antelación mediana de 80 días frente a 38), `adr`, `required_car_parking_spaces` y `total_of_special_requests`. Relaciones débiles y no lineales → esperamos que los modelos de árboles funcionen mejor que la regresión logística.

**Variables categóricas.** City Hotel cancela más que Resort (30 % vs 23,5 %); el segmento Online TA es el que más cancela (35 %); las reservas Non Refund se cancelan el 95 % de las veces. `country` tiene 177 valores y solo 50 con al menos 50 reservas → en el one-hot se agrupan los poco frecuentes.

**Año.** 2015 solo tiene datos desde julio y 2017 hasta agosto, y el modelo se usaría con años futuros → se elimina `arrival_date_year`. Se mantienen mes, semana y día por la estacionalidad.

## 4. Diseño del sistema

### Flujo

```
CSV original
   │  data_loader.cargar_datos()
   ▼
limpiar_datos()        ← duplicados, reservas sin huéspedes, adr erróneo
   │
dividir_train_val_test() ← 64/16/20 (train/validación/test) estratificado, random_state = 42
   │
   ▼
Pipeline de sklearn (uno por modelo, todos con el mismo preprocesado)
   ├─ "preparar":     FunctionTransformer(preparar_columnas)
   │                  agent/company → booleanos, elimina columnas con fuga y el año
   ├─ "preprocesado": ColumnTransformer
   │                  numéricas:   SimpleImputer(mediana) + StandardScaler
   │                  categóricas: SimpleImputer("Desconocido") + OneHotEncoder(min_frequency=50)
   └─ "modelo":       LogisticRegression | DecisionTree | RandomForest | XGBoost | LightGBM
   (la red de Keras usa "preparar" + "preprocesado" y se entrena aparte con fit/predict)
   │
evaluator              ← métricas en validación, curvas ROC, matrices de confusión, importancia de variables
   │
selección del mejor por F1 en validación → evaluación final (una vez) en test → models/best_model.pkl
   │
predictor.py           ← carga el modelo y predice sobre data/processed/test.csv (test completo)
```

### Decisiones principales

- **Un único Pipeline por modelo que incluye toda la preparación.** El modelo guardado recibe los datos con el mismo formato que el CSV original, así que en inferencia no hay que repetir ningún paso a mano y no hay riesgo de preprocesar distinto en entrenamiento y en predicción. Además, el imputador, el escalador y el one-hot solo se ajustan con train.
- **La limpieza de filas (duplicados, errores) no está dentro del Pipeline** porque solo tiene sentido al entrenar: en producción hay que predecir todas las reservas que lleguen.
- **Red neuronal de Keras usada con sus propios métodos.** `crear_red_neuronal` (`src/models.py`) devuelve un `Sequential` ya compilado y se incluye en `obtener_modelos` como un modelo más, sin envolverlo en ninguna clase. Como no va dentro de un Pipeline, el trainer ajusta el preprocesado con train, le pasa a la red la matriz transformada con `fit` (`validation_split` del 20 % y `EarlyStopping`), y obtiene la probabilidad con `predict` y la clase aplicando el umbral 0,5. Se guarda con `pickle` en un `.pkl`, junto con el preprocesado ajustado con train. Arquitectura: 64 → 32 neuronas ReLU con Dropout 0,2, salida sigmoide, optimizador Adam y pérdida `binary_crossentropy`.
- **Hiperparámetros razonables por defecto, sin optimizar** (por ejemplo, profundidad máxima 12 en el árbol para que no sobreajuste). Se ha priorizado comparar todos los modelos en igualdad de condiciones.
- **Todo lo configurable está en `src/config.py`** (rutas, semilla, columnas, métrica principal).

### Módulos

| Archivo | Contenido |
|---|---|
| `config.py` | Rutas, semilla, columnas numéricas/categóricas, columnas a eliminar, métrica principal |
| `data_loader.py` | `cargar_datos`, `limpiar_datos`, `preparar_columnas`, `separar_x_y`, `dividir_train_val_test` |
| `preprocessing.py` | `crear_preprocesador` (ColumnTransformer), `crear_pipeline_preprocesado` (preparación + preprocesado, sin modelo, para la red de Keras) y `crear_pipeline` |
| `models.py` | `obtener_modelos` y `crear_red_neuronal` (red de Keras) |
| `evaluator.py` | Métricas, tabla comparativa y gráficos |
| `trainer.py` | Script principal (`python -m src.trainer`) |
| `predictor.py` | Inferencia (`python -m src.predictor`) |

## 5. Resultados y elección final

### Métrica principal: F1-score

Se elige el **F1 de la clase "cancelada"** porque:

1. Las clases están desbalanceadas (72/28). Con accuracy, un modelo que nunca predijera cancelaciones ya sacaría un 72 %.
2. Los dos tipos de error tienen coste para el hotel: un falso negativo es una habitación que se queda vacía y un falso positivo es un cliente que llega a un hotel sobrevendido. El F1 combina precision y recall y penaliza que cualquiera de los dos sea bajo.
3. ROC-AUC se usa como métrica secundaria importante porque mide la capacidad de ordenar las reservas por riesgo sin depender del umbral 0,5.

### Comparativa (conjunto de validación, 13.957 reservas)

Los modelos se entrenan con train y se comparan en validación. El test se reserva para evaluar una sola vez el modelo elegido: si se usara el test para elegir, la métrica final estaría sesgada al alza, porque se habría escogido precisamente el modelo al que mejor le ha ido en esos datos. La red de Keras usa para el EarlyStopping su propio 20 % de train (`validation_split`), así que el conjunto de validación queda limpio para la comparación.

| Modelo | Accuracy | Precision | Recall | F1-score | ROC-AUC |
|---|---|---|---|---|---|
| **LightGBM** | **0,833** | 0,729 | **0,627** | **0,674** | **0,892** |
| XGBoost | 0,831 | 0,724 | 0,624 | 0,670 | 0,890 |
| Neural Network (Keras) | 0,827 | 0,713 | 0,622 | 0,664 | 0,883 |
| Random Forest | 0,832 | **0,752** | 0,581 | 0,655 | 0,892 |
| Decision Tree | 0,811 | 0,687 | 0,575 | 0,626 | 0,856 |
| Logistic Regression | 0,791 | 0,672 | 0,469 | 0,552 | 0,828 |

Gráfico interactivo de la comparativa: [comparativa_metricas_validacion.html](../outputs/comparativa_metricas_validacion.html)

![Curvas ROC](../outputs/curvas_roc_validacion.png)

![Matrices de confusión](../outputs/matrices_confusion_validacion.png)

### Análisis

- **Regresión logística** es el peor modelo, sobre todo en recall (0,47): solo puede aprender fronteras lineales y en el EDA vimos que las relaciones con la cancelación son débiles y no lineales (por ejemplo, el efecto del `lead_time` o de cada país).
- **Árbol de decisión** mejora mucho a la logística porque captura interacciones, pero un solo árbol es inestable y su ROC-AUC (0,856) queda por debajo de los métodos de ensemble.
- **Random Forest** tiene la mejor precision (0,752) y un ROC-AUC casi igual al de boosting, pero es más conservador al predecir cancelaciones (recall 0,581), por lo que su F1 es menor.
- **XGBoost y LightGBM** son los mejores: el boosting corrige secuencialmente los errores de los árboles anteriores y funciona muy bien con datos tabulares. La diferencia entre ellos (0,004 en F1) es demasiado pequeña para considerarla significativa con un solo split.
- **La red neuronal** queda cerca del boosting (F1 0,664), pero por detrás. Con datos tabulares y sin ajustar la arquitectura es lo habitual, y además tarda más en entrenar.

### Modelo elegido: LightGBM

Evaluación final en test (17.446 reservas que no se han usado ni para entrenar ni para elegir):

| LightGBM | Accuracy | Precision | Recall | F1-score | ROC-AUC |
|---|---|---|---|---|---|
| Validación | 0,833 | 0,729 | 0,627 | 0,674 | 0,892 |
| **Test** | **0,836** | **0,736** | **0,630** | **0,679** | **0,898** |

![Matriz de confusión LightGBM (test)](../outputs/matriz_confusion_mejor_modelo_test.png)

De las 4.802 reservas canceladas del test detecta 3.024 (recall 63 %), y de las 4.110 que marca como canceladas acierta 3.024 (precision 74 %). Las métricas de test son muy parecidas a las de validación, lo que indica que la selección no ha sobreajustado. Se guarda como `models/best_model.pkl` y es el que usa `predictor.py`.

### Importancia de variables (Random Forest)

Gráfico interactivo: [importancia_variables_rf.html](../outputs/importancia_variables_rf.html) (los valores también están en [importancia_variables_rf.csv](../outputs/importancia_variables_rf.csv)).

Las variables más importantes son `lead_time`, `adr`, `total_of_special_requests`, `country_PRT`, la fecha de llegada (semana y día), `required_car_parking_spaces`, `stays_in_week_nights` y el segmento Online TA, lo que coincide con lo observado en el EDA.

## 6. Reflexión crítica: limitaciones y mejoras

**Limitaciones**

- **Duplicados:** al no haber identificador de reserva, es posible que algunos duplicados fueran reservas reales (grupos). Eliminarlos cambia la distribución (del 37 % al 27,5 % de cancelaciones), así que los resultados no son directamente comparables con trabajos que usan el dataset completo.
- **Un único split de validación:** las diferencias pequeñas entre modelos (LightGBM vs XGBoost) pueden deberse al azar del split. Una validación cruzada sobre train + validación daría una comparación más robusta.
- **Split aleatorio y no temporal:** en la realidad se entrenaría con el pasado y se predeciría el futuro. Un split por fecha sería más realista y probablemente daría métricas algo peores.
- **Hiperparámetros sin optimizar** y umbral de decisión fijo en 0,5.
- **Posibles fugas parciales:** `booking_changes` y `days_in_waiting_list` pueden cambiar hasta el día de llegada, así que su valor final no se conoce del todo al hacer la reserva.
- **`country = PRT` es muy importante:** puede reflejar cómo se registraban las reservas en estos hoteles (en Portugal) más que un comportamiento real de los clientes, y el modelo podría no generalizar a otros hoteles.
- **Recall del 63 %:** más de un tercio de las cancelaciones no se detectan.

**Mejoras propuestas**

- Optimizar hiperparámetros con `RandomizedSearchCV` y validación cruzada estratificada.
- Ajustar el umbral de decisión según el coste real de cada tipo de error para el hotel (por ejemplo, subir el recall a costa de precision).
- Probar técnicas de balanceo (`class_weight`, SMOTE).
- Validación temporal (entrenar con 2015–2016 y evaluar con 2017).
- Registrar los experimentos con MLflow y exponer el modelo con una API (FastAPI).
- Interpretabilidad por reserva con SHAP.
