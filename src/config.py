from pathlib import Path

# Rutas
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "raw" / "dataset_practica_final.csv"
PROCESSED_DIR = BASE_DIR / "data" / "processed"
MODELS_DIR = BASE_DIR / "models"
OUTPUTS_DIR = BASE_DIR / "outputs"
BEST_MODEL_PATH = MODELS_DIR / "best_model.pkl"
TEST_PATH = PROCESSED_DIR / "test.csv"
PREDICCIONES_PATH = OUTPUTS_DIR / "predicciones.csv"

# Reproducibilidad y partición
RANDOM_STATE = 42
TEST_SIZE = 0.2
VAL_SIZE = 0.2
TARGET = "is_canceled"

# Columnas
COLUMNS_TO_DELETE = [
    "reservation_status",
    "reservation_status_date",
    "assigned_room_type",
    "arrival_date_year",
]

NUMERIC_COLUMNS = [
    "lead_time",
    "arrival_date_week_number",
    "arrival_date_day_of_month",
    "stays_in_weekend_nights",
    "stays_in_week_nights",
    "adults",
    "children",
    "babies",
    "is_repeated_guest",
    "previous_cancellations",
    "previous_bookings_not_canceled",
    "booking_changes",
    "days_in_waiting_list",
    "adr",
    "required_car_parking_spaces",
    "total_of_special_requests",
    "tiene_agente",
    "tiene_empresa",
]

CATEGORICAL_COLUMNS = [
    "hotel",
    "arrival_date_month",
    "meal",
    "country",
    "market_segment",
    "distribution_channel",
    "reserved_room_type",
    "deposit_type",
    "customer_type",
]

# Categorías poco frecuentes
MIN_FREQUENCY_CATEGORIA = 50

# Limpieza
ADR_MAXIMO = 5000  # problema adr = 5400

# Evaluación
METRICA_PRINCIPAL = "f1"
UMBRAL_CLASIFICACION = 0.5

# Entrenamiento de la red neuronal (Keras)
EPOCHS_RED = 50
BATCH_SIZE_RED = 256
VALIDATION_SPLIT_RED = 0.2  # parte del train que se usa como validación
PACIENCIA_RED = 5  # epochs sin mejorar val_loss antes de parar (EarlyStopping)