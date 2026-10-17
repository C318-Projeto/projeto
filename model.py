"""Preparação e treinamento da árvore de decisão."""

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split

# Códigos numéricos destas colunas representam categorias sem ordem.
CATEGORICAL = [
    "laufkont", "moral", "verw", "sparkont", "famges", "buerge",
    "weitkred", "wohn", "beruf", "telef", "gastarb",
]


def train_model(df):
    X, y = df.drop(columns="kredit"), df["kredit"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y,
    )
    preprocessing = ColumnTransformer(
        [("categorias", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL)],
        remainder="passthrough",
    )
    model = Pipeline([
        ("preprocessing", preprocessing),
        ("classifier", DecisionTreeClassifier(
            max_depth=5, min_samples_leaf=10, random_state=42,
        )),
    ])
    model.fit(X_train, y_train)
    return model, X_train, X_test, y_train, y_test
