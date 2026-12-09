import matplotlib

matplotlib.use("Agg")  # guardar figuras sin abrir ventanas (se ejecuta como script)
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

# Nombres de las clases (0 = no cancelada, 1 = cancelada)
NOMBRES_CLASES = ["No cancelada", "Cancelada"]


def calcular_metricas(y_true, y_pred, y_proba) -> dict:

    # Obtención de las métricas de evaluación
    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred)
    rec = recall_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred)
    auc = roc_auc_score(y_true, y_proba)

    return {"accuracy": acc, "precision": prec, "recall": rec, "f1": f1, "roc_auc": auc}


def mostrar_reporte_clasificacion(y_true, y_pred) -> str:
    reporte = classification_report(y_true, y_pred, target_names=NOMBRES_CLASES)
    print("\nReporte de clasificación:")
    print(reporte)
    return reporte


def evaluar_modelo(pipeline, X_test, y_test) -> tuple[dict, np.ndarray, np.ndarray]:
    y_pred = pipeline.predict(X_test)
    # Probabilidad de pertenencia a la clase positiva (1 = cancelada)
    y_proba = pipeline.predict_proba(X_test)[:, 1]
    return calcular_metricas(y_test, y_pred, y_proba), y_pred, y_proba


def evaluar_red_neuronal(
    red, X_test_transformado, y_test, umbral: float = 0.5
) -> tuple[dict, np.ndarray, np.ndarray]:
    """
    Igual que evaluar_modelo, pero para una red de Keras.

    red.predict devuelve directamente la probabilidad de la clase 1 (salida
    sigmoide) y la clase se obtiene aplicando el umbral, como en el notebook.
    """
    # Hacer predicciones y convertir probabilidades a 0/1
    y_pred_prob = red.predict(X_test_transformado, verbose=0).flatten()
    y_pred = (y_pred_prob > umbral).astype(int)
    return calcular_metricas(y_test, y_pred, y_pred_prob), y_pred, y_pred_prob


def tabla_comparativa(resultados: dict, metrica_principal: str) -> pd.DataFrame:
    """Tabla con una fila por modelo, ordenada por la métrica principal."""
    tabla = pd.DataFrame({nombre: r["metricas"] for nombre, r in resultados.items()}).T
    tabla.index.name = "modelo"
    return tabla.sort_values(metrica_principal, ascending=False).round(4)


# Gráficos con matplotlib
def _guardar_figura_matplotlib(ruta) -> None:
    """Guarda la figura actual de matplotlib y la cierra."""
    plt.tight_layout()
    plt.savefig(ruta, dpi=120)
    plt.close()


def graficar_curvas_roc(resultados: dict, y_test, ruta) -> None:
    """Curva ROC de todos los modelos en el mismo gráfico."""
    plt.figure(figsize=(8, 6))
    for nombre, r in resultados.items():
        # Curva ROC
        fpr, tpr, thresholds = roc_curve(y_test, r["y_proba"])
        plt.plot(fpr, tpr, label=f"{nombre} (AUC = {r['metricas']['roc_auc']:.2f})")
    plt.plot([0, 1], [0, 1], linestyle="--", color="grey")
    plt.xlabel("Tasa de Falsos Positivos (FPR)")
    plt.ylabel("Tasa de Verdaderos Positivos (TPR)")
    plt.title("Curva ROC")
    plt.legend()
    _guardar_figura_matplotlib(ruta)


def graficar_curva_roc(y_test, y_proba, ruta, titulo: str = "Curva ROC") -> None:
    """Curva ROC de un solo modelo"""
    fpr, tpr, thresholds = roc_curve(y_test, y_proba)
    auc = roc_auc_score(y_test, y_proba)
    plt.figure()
    plt.plot(fpr, tpr, label=f"AUC = {auc:.2f}")
    plt.plot([0, 1], [0, 1], linestyle="--", color="grey")
    plt.xlabel("Tasa de Falsos Positivos (FPR)")
    plt.ylabel("Tasa de Verdaderos Positivos (TPR)")
    plt.title(titulo)
    plt.legend()
    _guardar_figura_matplotlib(ruta)


def graficar_matrices_confusion(resultados: dict, y_test, ruta) -> None:
    """Una matriz de confusión por modelo (en una rejilla de 3 columnas)."""
    n = len(resultados)
    columnas = 3
    filas = (n + columnas - 1) // columnas
    fig, axes = plt.subplots(filas, columnas, figsize=(5 * columnas, 4.5 * filas))
    axes = np.ravel(axes)
    for ax, (nombre, r) in zip(axes, resultados.items()):
        # Mostramos la matriz de confusión
        cm = confusion_matrix(y_test, r["y_pred"])
        disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=NOMBRES_CLASES)
        disp.plot(cmap="Blues", values_format="d", colorbar=False, ax=ax)
        ax.set_title(nombre)
    for ax in axes[n:]:  # huecos vacíos si sobran
        ax.axis("off")
    _guardar_figura_matplotlib(ruta)


def graficar_matriz_confusion(y_test, y_pred, titulo, ruta) -> None:
    """Matriz de confusión de un solo modelo (se usa para el mejor modelo)."""
    cm = confusion_matrix(y_test, y_pred)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=NOMBRES_CLASES)
    disp.plot(cmap="Blues", values_format="d")
    plt.title(titulo)
    _guardar_figura_matplotlib(ruta)


def graficar_curva_aprendizaje(historial, ruta, metrica: str = "loss") -> None:
    """
    Curva de aprendizaje de la red de Keras (train vs validación por epoch)
    """
    # Se muestra la función de coste (o la métrica elegida) del modelo
    plt.figure()
    plt.plot(historial.history[metrica], label=f"{metrica.capitalize()} train")
    plt.plot(historial.history[f"val_{metrica}"], label=f"{metrica.capitalize()} val")
    plt.xlabel("Epoch")
    plt.ylabel(metrica.capitalize())
    plt.title("Curva de aprendizaje")
    plt.legend()
    _guardar_figura_matplotlib(ruta)


# Gráficos con Plotly con html
def graficar_importancia_variables(pipeline, ruta, top: int = 10) -> pd.Series:
    """Importancia de variables de un modelo de árboles"""
    nombres = pipeline.named_steps["preprocesado"].get_feature_names_out()

    # Importancia de variables
    col_importancia = pipeline.named_steps["modelo"].feature_importances_
    df_importancias = (
        pd.DataFrame({"variable": nombres, "importancia": col_importancia})
        .sort_values(by="importancia", ascending=True)
        .reset_index(drop=True)
    )

    fig = px.bar(
        df_importancias.tail(top),
        x="importancia",
        y="variable",
        text_auto=".3%",
        title=f"Importancia de las variables en el modelo Random Forest (top {top})",
        labels={"importancia": "Importancia", "variable": "Variable"},
        width=900,
        height=650,
    )
    fig.update_layout(xaxis_tickangle=-45)
    fig.write_html(ruta)

    return df_importancias.set_index("variable")["importancia"].sort_values(ascending=False)


def graficar_comparativa_metricas(tabla: pd.DataFrame, ruta, metrica: str) -> None:
    """Gráfico de barras con la métrica principal de cada modelo
    """
    df_resultados = tabla.reset_index().rename(columns={"modelo": "Tipo modelo"})

    fig = px.bar(
        df_resultados,
        x="Tipo modelo",
        y=metrica,
        title=f"Comparación de modelos en {metrica} (validación)",
        text=metrica,
    )

    # Mostramos en verde la barra del mejor modelo y el resto en gris
    max_metrica = df_resultados[metrica].max()
    fig.update_traces(
        marker_color=["green" if v == max_metrica else "gray" for v in df_resultados[metrica]],
        texttemplate="%{text:.2%}",
        textposition="outside",
    )
    fig.update_layout(
        yaxis=dict(range=[0, 1], tickformat=".2%"),
        uniformtext_minsize=8,
        uniformtext_mode="hide",
    )
    fig.write_html(ruta)
