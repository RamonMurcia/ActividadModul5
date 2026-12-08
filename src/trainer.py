import pickle
import time

import pandas as pd
from tensorflow.keras.callbacks import EarlyStopping

from src.config import (
    BATCH_SIZE_RED,
    BEST_MODEL_PATH,
    EPOCHS_RED,
    METRICA_PRINCIPAL,
    MODELS_DIR,
    OUTPUTS_DIR,
    PACIENCIA_RED,
    PROCESSED_DIR,
    TEST_PATH,
    UMBRAL_CLASIFICACION,
    VALIDATION_SPLIT_RED,
)
from src.data_loader import cargar_datos, dividir_train_val_test, limpiar_datos, separar_x_y
from src.evaluator import (
    evaluar_modelo,
    evaluar_red_neuronal,
    graficar_comparativa_metricas,
    graficar_curva_aprendizaje,
    graficar_curva_roc,
    graficar_curvas_roc,
    graficar_importancia_variables,
    graficar_matrices_confusion,
    graficar_matriz_confusion,
    mostrar_reporte_clasificacion,
    tabla_comparativa,
)
from src.models import es_red_neuronal, obtener_modelos
from src.preprocessing import crear_pipeline, crear_pipeline_preprocesado


def nombre_archivo(nombre_modelo: str, extension: str = ".pkl") -> str:
    """'Random Forest' -> 'random_forest.pkl'."""
    limpio = nombre_modelo.lower().replace("(", "").replace(")", "")
    return "_".join(limpio.split()) + extension


def guardar_pkl(objeto, ruta) -> None:
    """Guarda un objeto en disco con pickle."""
    with open(ruta, "wb") as f:
        pickle.dump(objeto, f)


def entrenar_red_neuronal(red, X_train_transformado, y_train):
    """Entrena la red de Keras: validation_split + EarlyStopping."""
    early_stopping = EarlyStopping(
        monitor="val_loss", 
        patience=PACIENCIA_RED,
        restore_best_weights=True,
    )

    history = red.fit(
        X_train_transformado,
        y_train,
        epochs=EPOCHS_RED,
        batch_size=BATCH_SIZE_RED,
        validation_split=VALIDATION_SPLIT_RED,
        verbose=0,
        callbacks=[early_stopping],
    )
    return history


def evaluar(modelo, X, X_transformado, y):
    """Evalúa un Pipeline de sklearn o la red de Keras sobre (X, y)."""
    if es_red_neuronal(modelo):
        return evaluar_red_neuronal(modelo, X_transformado, y, UMBRAL_CLASIFICACION)
    return evaluar_modelo(modelo, X, y)


def main() -> None:
    """Ejecuta el flujo completo de entrenamiento y comparación.

    - Los modelos se entrenan con train.
    - Se comparan y se elige el mejor con validación.
    - Solo el mejor se evalúa, una única vez, con test.
    """
    for carpeta in (MODELS_DIR, MODELS_DIR / "tests", OUTPUTS_DIR, PROCESSED_DIR):
        carpeta.mkdir(parents=True, exist_ok=True)

    # 1. Datos
    print("1. Cargando y limpiando datos")
    df = limpiar_datos(cargar_datos())
    df_train, df_val, df_test = dividir_train_val_test(df)
    X_train, y_train = separar_x_y(df_train)
    X_val, y_val = separar_x_y(df_val)
    X_test, y_test = separar_x_y(df_test)
    print(f"   Train: {X_train.shape} | Validación: {X_val.shape} | Test: {X_test.shape}")
    print(
        f"   % canceladas -> train: {y_train.mean():.3f} | validación: {y_val.mean():.3f}"
        f" | test: {y_test.mean():.3f}"
    )

    # Guardamos el test completo (con la variable objetivo) para predictor.py
    df_test.to_csv(TEST_PATH, index=False)

    # Preprocesado ajustado con train para la red de Keras, que no va en un Pipeline.
    # (El resto de modelos ajustan su propia copia dentro de su Pipeline.)
    preprocesador = crear_pipeline_preprocesado().fit(X_train, y_train)
    X_train_transformado = preprocesador.transform(X_train).to_numpy("float32")
    X_val_transformado = preprocesador.transform(X_val).to_numpy("float32")
    X_test_transformado = preprocesador.transform(X_test).to_numpy("float32")
    guardar_pkl(preprocesador, MODELS_DIR / "tests" / "preprocesador_red.pkl")

    # 2. Entrenamiento (train) y evaluación (validación) de cada modelo
    print("2. Entrenando modelos y evaluando en validación")
    resultados = {}
    for nombre, modelo in obtener_modelos(X_train_transformado.shape[1]).items():
        inicio = time.time()
        if es_red_neuronal(modelo):
            # El EarlyStopping usa su propio trozo de train (validation_split), así
            # el conjunto de validación queda limpio para comparar los modelos.
            historial = entrenar_red_neuronal(modelo, X_train_transformado, y_train)
            graficar_curva_aprendizaje(
                historial, OUTPUTS_DIR / f"curva_aprendizaje_{nombre_archivo(nombre, '.png')}"
            )
        else:
            modelo = crear_pipeline(modelo)
            modelo.fit(X_train, y_train)
        guardar_pkl(modelo, MODELS_DIR / "tests" / nombre_archivo(nombre))
        metricas, y_pred, y_proba = evaluar(modelo, X_val, X_val_transformado, y_val)
        segundos = time.time() - inicio

        resultados[nombre] = {
            "pipeline": modelo,  # Pipeline de sklearn o red de Keras
            "metricas": metricas,
            "y_pred": y_pred,
            "y_proba": y_proba,
        }
        print(
            f"   {nombre:<24} {METRICA_PRINCIPAL} = {metricas[METRICA_PRINCIPAL]:.4f}"
            f" | roc_auc = {metricas['roc_auc']:.4f} ({segundos:.0f} s)"
        )

    # 3. Comparación en validación
    print("3. Comparando modelos (validación)...")
    tabla = tabla_comparativa(resultados, METRICA_PRINCIPAL)
    tabla.to_csv(OUTPUTS_DIR / "comparativa_modelos_validacion.csv")
    print(tabla.to_string())

    graficar_curvas_roc(resultados, y_val, OUTPUTS_DIR / "curvas_roc_validacion.png")
    graficar_matrices_confusion(
        resultados, y_val, OUTPUTS_DIR / "matrices_confusion_validacion.png"
    )
    graficar_comparativa_metricas(
        tabla, OUTPUTS_DIR / "comparativa_metricas_validacion.html", METRICA_PRINCIPAL
    )
    importancias = graficar_importancia_variables(
        resultados["Random Forest"]["pipeline"], OUTPUTS_DIR / "importancia_variables_rf.html"
    )
    importancias.to_csv(OUTPUTS_DIR / "importancia_variables_rf.csv", header=["importancia"])

    # 4. Selección del mejor modelo (validación) y evaluación final en test
    mejor = tabla.index[0]
    mejor_modelo = resultados[mejor]["pipeline"]
    print(f"4. Mejor modelo según {METRICA_PRINCIPAL} en validación: {mejor}")
    metricas_test, y_pred_test, y_proba_test = evaluar(mejor_modelo, X_test, X_test_transformado, y_test)
    tabla_test = pd.DataFrame(
        {"validacion": tabla.loc[mejor], "test": pd.Series(metricas_test).round(4)}
    )
    tabla_test.index.name = "metrica"
    tabla_test.to_csv(OUTPUTS_DIR / "metricas_test_mejor_modelo.csv")
    print("   Métricas del mejor modelo (validación vs test):")
    print(tabla_test.to_string())
    mostrar_reporte_clasificacion(y_test, y_pred_test)

    graficar_matriz_confusion(
        y_test,
        y_pred_test,
        f"Matriz de confusión (test) - {mejor}",
        OUTPUTS_DIR / "matriz_confusion_mejor_modelo_test.png",
    )
    graficar_curva_roc(
        y_test,
        y_proba_test,
        OUTPUTS_DIR / "curva_roc_mejor_modelo_test.png",
        f"Curva ROC (test) - {mejor}",
    )
    # Un único .pkl: la red de Keras necesita además el preprocesado ajustado con
    # train; los Pipelines de sklearn ya lo llevan dentro.
    guardar_pkl(
        {
            "nombre": mejor,
            "modelo": mejor_modelo,
            "preprocesador": preprocesador if es_red_neuronal(mejor_modelo) else None,
        },
        BEST_MODEL_PATH,
    )

    (OUTPUTS_DIR / "mejor_modelo.txt").write_text(
        f"{mejor}\n"
        f"{METRICA_PRINCIPAL} validación = {tabla.loc[mejor, METRICA_PRINCIPAL]}\n"
        f"{METRICA_PRINCIPAL} test = {metricas_test[METRICA_PRINCIPAL]:.4f}\n",
        encoding="utf-8",
    )
    print(f"   Guardado en {BEST_MODEL_PATH}")
    print(f"   Test completo en {TEST_PATH}")
    print(f"   Gráficos y tablas en {OUTPUTS_DIR}")


if __name__ == "__main__":
    main()
