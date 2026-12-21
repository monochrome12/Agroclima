"""Latih dan evaluasi Random Forest tanpa N, P, K. Jalankan: python train.py"""
from pathlib import Path
import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             make_scorer, top_k_accuracy_score)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split

DIR = Path(__file__).parent
FITUR = ["temperature", "humidity", "ph", "rainfall"]


def muat_data():
    df = pd.read_csv(DIR / "Crop_recommendation.csv")
    return df[FITUR], df["label"]


def buat_model():
    return RandomForestClassifier(n_estimators=200, min_samples_leaf=2, random_state=42)


def latih():
    """Model akhir memakai seluruh data."""
    X, y = muat_data()
    model = buat_model().fit(X, y)
    joblib.dump(model, DIR / "model.joblib", compress=3)
    return model


def evaluasi():
    X, y = muat_data()
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
    m = buat_model().fit(Xtr, ytr)
    pred = m.predict(Xte)
    top3 = make_scorer(top_k_accuracy_score, k=3, response_method="predict_proba")
    cv = cross_validate(buat_model(), X, y, cv=StratifiedKFold(5, shuffle=True, random_state=42),
                        scoring={"top1": "accuracy", "top3": top3})
    laporan = "\n".join([
        f"Data uji 20% - akurasi top-1: {accuracy_score(yte, pred):.4f}",
        f"Data uji 20% - akurasi top-3: {top_k_accuracy_score(yte, m.predict_proba(Xte), k=3):.4f}",
        f"5-fold CV - top-1: {cv['test_top1'].mean():.4f} +/- {cv['test_top1'].std():.4f}",
        f"5-fold CV - top-3: {cv['test_top3'].mean():.4f} +/- {cv['test_top3'].std():.4f}",
        "Kepentingan fitur: " + ", ".join(f"{f}={v:.3f}" for f, v in zip(FITUR, m.feature_importances_)),
        "", classification_report(yte, pred, digits=3),
    ])
    (DIR / "evaluasi.txt").write_text(laporan)
    pd.DataFrame(confusion_matrix(yte, pred, labels=m.classes_), index=m.classes_,
                 columns=m.classes_).to_csv(DIR / "confusion_matrix.csv")
    print(laporan)


if __name__ == "__main__":
    evaluasi()
    latih()
