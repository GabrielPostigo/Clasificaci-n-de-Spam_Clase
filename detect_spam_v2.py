"""Versión 2 del clasificador de spam: corrige los fallos de evaluación del notebook.

Cambios frente al notebook:
- Elimina los 415 mensajes duplicados antes de dividir (si no, el mismo mensaje cae en train y test).
- Split estratificado: mantiene el 13 % de spam en train y test.
- Pipeline TF-IDF + modelo: el vectorizador se ajusta dentro de cada fold de la validación cruzada.
- GridSearch optimiza F1 de la clase spam, no accuracy (con 87 % de ham, "todo es ham" ya da 0.87).
- Compara contra un baseline trivial.

Ejecutar: .venv/bin/python spam_v2.py
"""
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import classification_report, f1_score
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

df = pd.read_csv("data/spam.csv").drop_duplicates(subset="Message")
X, y = df["Message"], (df["Category"] == "spam").astype(int)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, stratify=y, random_state=1)
assert not set(X_train) & set(X_test), "fuga: mensajes repetidos entre train y test"

pipe = Pipeline([("tfidf", TfidfVectorizer()), ("clf", LinearSVC(random_state=1))])
grid = GridSearchCV(
    pipe,
    {
        "tfidf__ngram_range": [(1, 1), (1, 2)],
        "tfidf__sublinear_tf": [False, True],
        "clf__C": [0.1, 1, 10],
        "clf__class_weight": [None, "balanced"],
    },
    scoring="f1",
    cv=5,
    n_jobs=-1,
).fit(X_train, y_train)

baseline = DummyClassifier(strategy="most_frequent").fit(X_train, y_train)
print(f"Baseline 'todo es ham': accuracy={baseline.score(X_test, y_test):.3f}  F1 spam=0.000")
print("Mejores parámetros:", grid.best_params_)
print(f"F1 spam (CV): {grid.best_score_:.3f}")
pred = grid.predict(X_test)
print(f"F1 spam (test): {f1_score(y_test, pred):.3f}\n")
print(classification_report(y_test, pred, target_names=["Not Spam", "Spam"]))

# Palabras con más peso hacia spam: útil para explicar el modelo en la entrevista.
vocab = grid.best_estimator_["tfidf"].get_feature_names_out()
coefs = grid.best_estimator_["clf"].coef_[0]
print("Top 15 términos spam:", ", ".join(vocab[i] for i in coefs.argsort()[-15:][::-1]))
