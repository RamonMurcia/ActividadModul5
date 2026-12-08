from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from src.config import CATEGORICAL_COLUMNS, MIN_FREQUENCY_CATEGORIA, NUMERIC_COLUMNS
from src.data_loader import preparar_columnas


def crear_preprocesador() -> ColumnTransformer:
    """Devuelve el ColumnTransformer que se aplica antes de cualquier modelo.

    - Numéricas: los nulos (solo hay 4 en `children`) se rellenan con la mediana
      y después se escalan. El escalado es necesario para la regresión logística
      y la red neuronal; a los árboles no les afecta.
    - Categóricas: los nulos (`country`) pasan a "Desconocido" y se aplica
      one-hot. Las categorías poco frecuentes o no vistas en train se agrupan.
    """
    numericas = Pipeline(
        [
            ("imputar", SimpleImputer(strategy="median")),
            ("escalar", StandardScaler()),
        ]
    )
    categoricas = Pipeline(
        [
            ("imputar", SimpleImputer(strategy="constant", fill_value="Desconocido")),
            (
                "onehot",
                OneHotEncoder(
                    handle_unknown="infrequent_if_exist",
                    min_frequency=MIN_FREQUENCY_CATEGORIA,
                    sparse_output=False,  # matriz densa (la red de Keras la recibe tal cual)
                ),
            ),
        ]
    )
    preprocesador = ColumnTransformer(
        [
            ("num", numericas, NUMERIC_COLUMNS),
            ("cat", categoricas, CATEGORICAL_COLUMNS),
        ],
        remainder="drop",
    )
    # Devolver un DataFrame con nombres de columna (no funcionaría para matrices dispersas y evita avisos de LightGBM)
    return preprocesador.set_output(transform="pandas")


def crear_pipeline_preprocesado() -> Pipeline:
    """
    Preparación de columnas + preprocesado, sin modelo.

    Es lo que se usa con la red de Keras, que no va dentro de un Pipeline:
    se ajusta con train y se le pasa a la red la matriz ya transformada.
    """
    return Pipeline(
        [
            ("preparar", FunctionTransformer(preparar_columnas)),
            ("preprocesado", crear_preprocesador()),
        ]
    )


def crear_pipeline(modelo) -> Pipeline:
    """Une preparación de columnas + preprocesado + modelo en un único Pipeline."""
    return Pipeline([*crear_pipeline_preprocesado().steps, ("modelo", modelo)])
