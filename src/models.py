import tensorflow as tf

from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from tensorflow.keras import layers, models
from xgboost import XGBClassifier

from src.config import RANDOM_STATE


def crear_red_neuronal(n_entradas: int) -> models.Sequential:
    tf.keras.utils.set_random_seed(RANDOM_STATE)
    learning_rate = 0.001
    optimizer = tf.keras.optimizers.Adam(learning_rate=learning_rate)

    modelo_red = models.Sequential(layers=[
        layers.Input(shape=(n_entradas,), name="Capa de entrada"),
        layers.Dense(64, activation="relu", name="h1"),
        layers.Dropout(0.2),
        layers.Dense(32, activation="relu", name="h2"),
        layers.Dropout(0.2),
        layers.Dense(1, activation="sigmoid", name="o1"),
    ])

    modelo_red.compile(optimizer=optimizer, loss="binary_crossentropy", metrics=["accuracy"])
    return modelo_red


def obtener_modelos(n_entradas: int) -> dict:
    """
    Devuelve un diccionario {nombre: modelo sin entrenar}.

    Los hiperparámetros son valores razonables por defecto, sin optimizar.
    Podríamos aplicar GridSearchCV, pero no tenemos tiempo suficiente para implementarla.
    Bastaría con sustituir cada modelo por una GridSearchCV(modelo, param_grid=...) y ajustar con train.
    `n_entradas` solo lo usa la red neuronal (tamaño de su capa de entrada).
    """
    return {
        "Logistic Regression": LogisticRegression(max_iter=1000),
        "Decision Tree": DecisionTreeClassifier(
            max_depth=12, min_samples_leaf=5, random_state=RANDOM_STATE
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=200, min_samples_leaf=2, n_jobs=-1, random_state=RANDOM_STATE
        ),
        "XGBoost": XGBClassifier(
            n_estimators=300, learning_rate=0.1, max_depth=6,
            eval_metric="logloss", n_jobs=-1, random_state=RANDOM_STATE,
        ),
        "LightGBM": LGBMClassifier(
            n_estimators=300, learning_rate=0.1, random_state=RANDOM_STATE, verbose=-1
        ),
        "Neural Network (Keras)": crear_red_neuronal(n_entradas),
    }


def es_red_neuronal(modelo) -> bool:
    """
    True si el modelo es una red de Keras (se entrena y guarda distinto).
    """
    return isinstance(modelo, models.Sequential)
