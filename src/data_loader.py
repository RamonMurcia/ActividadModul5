"""Carga y preparación de los datos de reservas de hotel."""
import pandas as pd

from src.config import COLUMNS_TO_DELETE, DATA_PATH, TARGET


def cargar_datos(ruta=DATA_PATH) -> pd.DataFrame:
    """Lee el CSV original y devuelve un DataFrame."""
    return pd.read_csv(ruta)


def _marcar_presencia(df: pd.DataFrame, columna: str, nueva: str) -> pd.DataFrame:
    """Crea ``nueva`` (1 si ``columna`` tiene valor, 0 si es nula) y borra ``columna``.

    Modifica ``df`` en su sitio: quien la llama debe pasarle una copia.
    """
    df[nueva] = df[columna].notna().astype(int)
    return df.drop(columns=columna)


def preparar_columnas(df: pd.DataFrame) -> pd.DataFrame:
    """Transforma columnas. Se usa tanto en entrenamiento como en inferencia."""
    df = df.copy()
    df = _marcar_presencia(df, "agent", "tiene_agente")
    df = _marcar_presencia(df, "company", "tiene_empresa")
    return df.drop(columns=COLUMNS_TO_DELETE, errors="ignore")


def separar_x_y(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Separa las variables independientes (X) de la variable objetivo (y)."""
    return df.drop(columns=[TARGET]), df[TARGET]


def cargar_y_preparar() -> tuple[pd.DataFrame, pd.Series]:
    """Flujo completo de datos: cargar -> preparar columnas -> separar X e y."""
    df = cargar_datos()
    df = preparar_columnas(df)
    return separar_x_y(df)

