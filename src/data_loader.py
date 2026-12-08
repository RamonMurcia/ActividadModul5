import pandas as pd
from sklearn.model_selection import train_test_split

from src.config import (
    ADR_MAXIMO,
    COLUMNS_TO_DELETE,
    DATA_PATH,
    RANDOM_STATE,
    TARGET,
    TEST_SIZE,
    VAL_SIZE,
)


def cargar_datos(ruta=DATA_PATH) -> pd.DataFrame:
    """Lee el CSV original y devuelve un DataFrame."""
    return pd.read_csv(ruta)


def limpiar_datos(df: pd.DataFrame) -> pd.DataFrame:
    """Elimina duplicados y filas erróneas. Solo se usa para entrenar.

    - Los duplicados se quitan lo primero, con los datos en bruto, para que una
      misma reserva no pueda acabar a la vez en train y en test.
    - Reservas sin ningún huésped (adultos + niños + bebés = 0).
    - Precios (adr) negativos o absurdamente altos.
    """
    df = df.drop_duplicates()

    huespedes = df["adults"] + df["children"].fillna(0) + df["babies"]
    df = df[huespedes > 0]
    df = df[(df["adr"] >= 0) & (df["adr"] <= ADR_MAXIMO)]

    return df


def _marcar_presencia(df: pd.DataFrame, columna: str, nueva: str) -> pd.DataFrame:
    """Crea ``nueva`` (1 si ``columna`` tiene valor, 0 si es nula) y borra ``columna``.

    Modifica ``df`` en su sitio: quien la llama debe pasarle una copia.
    """
    df[nueva] = df[columna].notna().astype(int)
    return df.drop(columns=columna)


def preparar_columnas(df: pd.DataFrame) -> pd.DataFrame:
    """Transforma columnas. Se usa tanto en entrenamiento como en inferencia.

    Es el primer paso del Pipeline de sklearn, por eso el modelo guardado
    acepta directamente datos con el formato del CSV original.
    """
    df = df.copy()
    df = _marcar_presencia(df, "agent", "tiene_agente")
    df = _marcar_presencia(df, "company", "tiene_empresa")
    return df.drop(columns=COLUMNS_TO_DELETE + [TARGET], errors="ignore")


def separar_x_y(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Separa las variables independientes (X) de la variable objetivo (y)."""
    return df.drop(columns=[TARGET]), df[TARGET]


def dividir_train_val_test(
    df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Divide en train, validación y test manteniendo la proporción de cancelaciones.

    - train: para ajustar los modelos.
    - validación: para compararlos y elegir el mejor.
    - test: solo se usa al final, una vez, con el modelo elegido.
    """
    df_resto, df_test = train_test_split(
        df, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=df[TARGET]
    )
    df_train, df_val = train_test_split(
        df_resto, test_size=VAL_SIZE, random_state=RANDOM_STATE, stratify=df_resto[TARGET]
    )
    return df_train, df_val, df_test
