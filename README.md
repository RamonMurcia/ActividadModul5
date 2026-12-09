# Predicción de cancelaciones de reservas de hotel

Práctica final del módulo de Machine Learning y Deep Learning (Máster en IA, Cloud Computing y DevOps – PontIA).

Sistema que entrena, evalúa y compara varios modelos de clasificación binaria, selecciona el mejor según una métrica principal y lo deja listo para hacer predicciones sobre reservas nuevas.

## Autores

Ramón Murcia y Javier Santamaría Beaucourt

Hemos colaborado conjuntamente a través de reuniones para poder desarrollar el proyecto. Cada uno ha aportado lo mismo en el análisis exploratorio inicial, configuración del proyecto y carga de datos, además del preprocesado, modelos, entrenamiento, evaluación, inferencia y documentación.


## Problema y datos

Una cancelación de última hora deja una habitación vacía que el hotel ya no puede vender. Si el hotel sabe con antelación qué reservas tienen más probabilidad de cancelarse, puede aplicar overbooking controlado, pedir depósitos o contactar al cliente.

- **Dataset:** `data/raw/dataset_practica_final.csv`, 119.390 reservas de un City Hotel y un Resort Hotel (2015–2017) con 32 columnas.
- **Variable objetivo:** `is_canceled` (1 = cancelada, 0 = no cancelada).
- Tras eliminar duplicados y errores quedan **87.228 reservas, de las cuales el 27,5 % están canceladas** (clases desbalanceadas).

<details>
<summary>Descripción de las variables</summary>

| Nombre Variable                  | Descripción                                              |
| -------------------------------- | -------------------------------------------------------- |
| `hotel`                          | Tipo de hotel: City Hotel o Resort Hotel                 |
| `is_canceled`                    | Variable objetivo: 1 si fue cancelado, 0 si no           |
| `lead_time`                      | Días entre la reserva y la fecha de llegada              |
| `arrival_date_year`              | Año de llegada                                           |
| `arrival_date_month`             | Mes de llegada                                           |
| `arrival_date_week_number`       | Número de la semana del año                              |
| `arrival_date_day_of_month`      | Día del mes de llegada                                   |
| `stays_in_weekend_nights`        | Noches de fin de semana reservadas                       |
| `stays_in_week_nights`           | Noches entre semana reservadas                           |
| `adults`                         | Número de adultos                                        |
| `children`                       | Número de niños                                          |
| `babies`                         | Número de bebés                                          |
| `meal`                           | Tipo de comida reservada                                 |
| `country`                        | País de origen del cliente                               |
| `market_segment`                 | Canal de marketing (online, offline, grupos...)          |
| `distribution_channel`           | Canal de distribución (directo, TA/TO...)                |
| `is_repeated_guest`              | 1 si el cliente ha estado anteriormente                  |
| `previous_cancellations`         | Nº de cancelaciones anteriores                           |
| `previous_bookings_not_canceled` | Nº de reservas previas no canceladas                     |
| `reserved_room_type`             | Tipo de habitación reservada                             |
| `assigned_room_type`             | Tipo de habitación asignada                              |
| `booking_changes`                | Nº de cambios en la reserva                              |
| `deposit_type`                   | Tipo de depósito: No Deposit, Refundable, etc.           |
| `agent`                          | ID del agente (puede ser nulo)                           |
| `company`                        | ID de la empresa (puede ser nulo)                        |
| `days_in_waiting_list`           | Días en lista de espera                                  |
| `customer_type`                  | Tipo de cliente: Transient, Group, etc.                  |
| `adr`                            | Average Daily Rate (precio promedio por noche)           |
| `required_car_parking_spaces`    | Plazas de parking solicitadas                            |
| `total_of_special_requests`      | Nº de peticiones especiales                              |
| `reservation_status`             | Estado final de la reserva: Check-Out, Canceled, No-Show |
| `reservation_status_date`        | Fecha en que se actualizó el estado                      |

Fuente del dataset: material de la asignatura (Sergio Benito Martín, PontIA).
</details>

## Estructura del proyecto

```
ActividadModul5/
├── data/
│   ├── raw/                      # Dataset original
│   └── processed/                # Conjunto de test (lo genera trainer.py)
├── docs/
│   └── informe_final.md          # Informe final de la práctica
├── models/                       # Modelos entrenados (no se suben al repo, los genera trainer.py)
│   ├── tests/                    # Un .pkl por cada modelo comparado
│   └── best_model.pkl            # Mejor modelo, usado en inferencia
├── notebooks/
│   └── 01_eda.ipynb              # Análisis exploratorio de datos
├── outputs/                      # Tabla comparativa, curvas ROC, matrices de confusión...
├── src/
│   ├── config.py                 # Rutas, semilla, columnas y métrica principal
│   ├── data_loader.py            # Carga, limpieza y división train/test/val
│   ├── preprocessing.py          # ColumnTransformer y Pipeline de sklearn
│   ├── models.py                 # Modelos a comparar (incluida la red de Keras)
│   ├── evaluator.py              # Métricas y gráficos
│   ├── trainer.py                # Script principal: lanza todo el flujo excepto la predicción
│   └── predictor.py              # Predicciones con el mejor modelo
├── pyproject.toml / uv.lock      # Entorno con uv
├── requirements.txt              # Dependencias con versión fija
└── README.md
```

## Instrucciones de ejecución

Requisitos: **Python 3.12** (probado con 3.12.15 en Windows 11). Todos los comandos se lanzan desde la raíz del proyecto.

### 1. Crear el entorno virtual e instalar dependencias

Con [uv](https://docs.astral.sh/uv/) (recomendado, usa `uv.lock`):

```bash
uv sync
```

O con `venv` + `pip`:

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# Linux / macOS
source .venv/bin/activate

pip install -r requirements.txt
```

### 2. Entrenar y comparar los modelos

```bash
python -m src.trainer          # o: uv run python -m src.trainer
```

Tarda alrededor de 1 minuto. Divide los datos en train (64 %), validación (16 %) y test (20 %), entrena los 6 modelos con train, elige el mejor por F1 y solo ese se evalúa una vez en test. Guarda:

- En `models/`:
  - `tests/*.pkl`: un modelo por cada uno de los 6 comparados
  - `tests/preprocesador_red.pkl`: preprocesado ajustado con train que usa la red de Keras
  - `best_model.pkl`: el mejor modelo, usado en inferencia
- En `outputs/`, comparación en validación:
  - `comparativa_modelos_validacion.csv`: tabla con las métricas de cada modelo
  - `comparativa_metricas_validacion.html`: gráfico de barras con la métrica principal
  - `curvas_roc_validacion.png` y `matrices_confusion_validacion.png`
  - `curva_aprendizaje_neural_network_keras.png`: pérdida en train y validación por epoch de la red
  - `importancia_variables_rf.html` y `importancia_variables_rf.csv`: importancia de variables del Random Forest
- En `outputs/`, evaluación final del mejor modelo en test:
  - `metricas_test_mejor_modelo.csv`: métricas en validación y en test
  - `matriz_confusion_mejor_modelo_test.png` y `curva_roc_mejor_modelo_test.png`
  - `mejor_modelo.txt`: nombre del mejor modelo y su F1 en validación y test
- `data/processed/test.csv`: el conjunto de test completo, con la variable objetivo

### 3. Hacer predicciones con el mejor modelo

```bash
python -m src.predictor
```

No recibe argumentos: lee `data/processed/test.csv`, añade a cada reserva las columnas `probabilidad_cancelacion` y `prediccion`, guarda el resultado en `outputs/predicciones.csv` e imprime las métricas sobre el test.

### 4. Notebook de EDA

Abrir `notebooks/01_eda.ipynb` con el kernel del entorno `.venv` (en VS Code o con Jupyter) y ejecutar todas las celdas.

## Resultados y conclusiones

**Métrica principal: F1-score de la clase "cancelada".** Las clases están desbalanceadas (72/28): un modelo que dijera siempre "no cancelada" tendría un 72 % de accuracy sin servir para nada. Al hotel le cuestan tanto los falsos negativos (cancelación no detectada → habitación vacía) como los falsos positivos (reserva que sí llega y se ha sobrevendido → cliente al que reubicar), y el F1 equilibra precision y recall. Como métricas secundarias se muestran accuracy, precision, recall y ROC-AUC.

Los modelos se comparan en el conjunto de **validación** (13.957 reservas, 16 %). El test no se usa para elegir: si se eligiera el mejor modelo mirando el test, su métrica en test saldría optimista.

| Modelo | Accuracy | Precision | Recall | F1-score | ROC-AUC |
|---|---|---|---|---|---|
| **LightGBM** | **0,833** | 0,729 | **0,627** | **0,674** | **0,892** |
| XGBoost | 0,831 | 0,724 | 0,624 | 0,670 | 0,890 |
| Neural Network (Keras) | 0,827 | 0,713 | 0,622 | 0,664 | 0,883 |
| Random Forest | 0,832 | **0,752** | 0,581 | 0,655 | 0,892 |
| Decision Tree | 0,811 | 0,687 | 0,575 | 0,626 | 0,856 |
| Logistic Regression | 0,791 | 0,672 | 0,469 | 0,552 | 0,828 |

Evaluación final del modelo elegido en el conjunto de **test** (17.446 reservas, 20 %), que no se ha usado para nada antes:

| LightGBM | Accuracy | Precision | Recall | F1-score | ROC-AUC |
|---|---|---|---|---|---|
| Validación | 0,833 | 0,729 | 0,627 | 0,674 | 0,892 |
| **Test** | **0,836** | **0,736** | **0,630** | **0,679** | **0,898** |

![Curvas ROC (validación)](outputs/curvas_roc_validacion.png)

![Matriz de confusión del mejor modelo (test)](outputs/matriz_confusion_mejor_modelo_test.png)

**Conclusiones**

- **Modelo elegido: LightGBM**, el mejor en F1 y también en ROC-AUC en validación. XGBoost queda prácticamente empatado (diferencia de 0,004 en F1), así que cualquiera de los dos sería una buena opción.
- Los modelos de boosting y bosques superan claramente a la regresión logística: las relaciones entre las variables y la cancelación no son lineales (ver EDA).
- Random Forest tiene la mejor precision pero menos recall: se equivoca menos cuando dice "cancelada", pero detecta menos cancelaciones.
- En test, el mejor modelo detecta un 63 % de las cancelaciones y acierta en un 74 % de las reservas que marca como canceladas. Las métricas de test son muy parecidas a las de validación, así que no hay señal de que la selección haya sobreajustado.
- Las variables más importantes son `lead_time`, `adr`, `total_of_special_requests` y que el cliente sea de Portugal.

El análisis completo, las limitaciones y las posibles mejoras están en el [informe final](docs/informe_final.md).
