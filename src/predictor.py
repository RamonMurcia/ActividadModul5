import pickle

import pandas as pd

from src.config import (
    BEST_MODEL_PATH,
    PREDICCIONES_PATH,
    TARGET,
    TEST_PATH,
    UMBRAL_CLASIFICACION,
)
from src.evaluator import calcular_metricas


def cargar_pkl(ruta):
    """Carga un objeto guardado con pickle."""
    with open(ruta, "rb") as f:
        return pickle.load(f)


def cargar_modelo():
    """Carga el mejor modelo guardado por el trainer.

    Devuelve (modelo, preprocesador):
    - Modelo de sklearn: el Pipeline completo y preprocesador = None.
    - Red de Keras: la red y el preprocesado ajustado con train.
    """
    if not BEST_MODEL_PATH.exists():
        raise FileNotFoundError(
            f"No existe {BEST_MODEL_PATH} "
            "Ejecuta primero el entrenamiento: python -m src.trainer"
        )
    guardado = cargar_pkl(BEST_MODEL_PATH)
    return guardado["modelo"], guardado["preprocesador"]


def predecir(modelo, df: pd.DataFrame, preprocesador=None) -> pd.DataFrame:
    """Añade al DataFrame la predicción (0/1) y la probabilidad de cancelación."""
    X = df.drop(columns=[TARGET], errors="ignore")
    if preprocesador is None:  # Pipeline de sklearn
        probabilidad = modelo.predict_proba(X)[:, 1]
        prediccion = modelo.predict(X)
    else:  # red de Keras: primero el preprocesado y después predict (salida sigmoide)
        X_transformado = preprocesador.transform(X).to_numpy("float32")
        probabilidad = modelo.predict(X_transformado, verbose=0).flatten()
        prediccion = (probabilidad > UMBRAL_CLASIFICACION).astype(int)
    resultado = df.copy()
    resultado["probabilidad_cancelacion"] = probabilidad.round(4)
    resultado["prediccion"] = prediccion
    return resultado


def main() -> None:
    """Predice sobre el test completo guardado por el trainer y guarda el resultado."""
    if not TEST_PATH.exists():
        raise FileNotFoundError(
            f"No existe {TEST_PATH}. Ejecuta primero el entrenamiento: python -m src.trainer"
        )
    modelo, preprocesador = cargar_modelo()
    df = pd.read_csv(TEST_PATH)
    resultado = predecir(modelo, df, preprocesador)
    resultado.to_csv(PREDICCIONES_PATH, index=False)

    print(resultado[["hotel", "lead_time", "deposit_type",
                     "probabilidad_cancelacion", "prediccion"]].head(10).to_string())
    print()

    # Comprobamos el rendimiento real
    metricas = calcular_metricas(
        resultado[TARGET], resultado["prediccion"], resultado["probabilidad_cancelacion"]
    )
    print("Métricas sobre el test:")
    for nombre, valor in metricas.items():
        print(f"{nombre} {valor}")


if __name__ == "__main__":
    main()
