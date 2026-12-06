from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "dataset_practica_final.csv"

RANDOM_STATE = 42
TEST_SIZE = 0.2
TARGET = "is_canceled"

COLUMNAS_A_ELIMINAR = ["reservation_status", "reservation_status_date"]