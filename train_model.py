
import pandas as pd
import numpy as np
import joblib

import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)


# =====================================
# 1. MEMUAT DATASET
# =====================================

print("\nMEMUAT DATASET")
print("=" * 50)

df = pd.read_csv("dataset_landmark.csv")

X = df.drop(columns=["label"])
y = df["label"]

print("Jumlah data:", len(df))
print("Jumlah fitur:", X.shape[1])
print("Jumlah kelas:", y.nunique())


# =====================================
# 2. MEMBAGI DATA TRAINING DAN TESTING
# =====================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\nPEMBAGIAN DATA")
print("=" * 50)

print("Data training:", len(X_train))
print("Data testing:", len(X_test))


# =====================================
# 3. MEMBUAT MODEL RANDOM FOREST
# =====================================

print("\nPROSES TRAINING")
print("=" * 50)

model = RandomForestClassifier(
    n_estimators=200,
    random_state=42,
    class_weight="balanced",
    n_jobs=-1
)

model.fit(X_train, y_train)

print("Training selesai!")


# =====================================
# 4. PREDIKSI DATA TESTING
# =====================================

y_pred = model.predict(X_test)


# =====================================
# 5. EVALUASI MODEL
# =====================================

accuracy = accuracy_score(y_test, y_pred)

print("\nHASIL EVALUASI MODEL")
print("=" * 50)

print(f"Akurasi: {accuracy * 100:.2f}%")

print("\nCLASSIFICATION REPORT")
print("-" * 50)

print(
    classification_report(
        y_test,
        y_pred,
        zero_division=0
    )
)


# =====================================
# 6. MEMBUAT CONFUSION MATRIX
# =====================================

labels = sorted(y.unique())

cm = confusion_matrix(
    y_test,
    y_pred,
    labels=labels
)

plt.figure(figsize=(14, 11))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=labels,
    yticklabels=labels
)

plt.title("Confusion Matrix - BISINDO Alphabet")
plt.xlabel("Prediksi")
plt.ylabel("Aktual")
plt.tight_layout()

plt.savefig(
    "confusion_matrix.png",
    dpi=300
)

plt.show()


# =====================================
# 7. DETAIL KESALAHAN PREDIKSI
# =====================================

print("\nDETAIL KESALAHAN PREDIKSI")
print("=" * 50)

errors = []

for i, actual in enumerate(labels):

    for j, predicted in enumerate(labels):

        if i != j and cm[i][j] > 0:

            errors.append((
                actual,
                predicted,
                cm[i][j]
            ))

errors.sort(
    key=lambda item: item[2],
    reverse=True
)

print("Huruf aktual -> Prediksi | Jumlah")
print("-" * 50)

for actual, predicted, count in errors:

    print(
        f"{actual} -> {predicted} | {count}"
    )


# =====================================
# 8. MENYIMPAN MODEL
# =====================================

joblib.dump(
    model,
    "models/random_forest_model.pkl"
)

print("\nMODEL BERHASIL DISIMPAN")
print("File: models/random_forest_model.pkl")

print("\nPROSES SELESAI")
