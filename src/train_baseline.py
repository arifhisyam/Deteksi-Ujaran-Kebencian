"""Latih model baseline: TF-IDF + Logistic Regression.

Jalankan dari folder utama repo:
    python -m src.train_baseline

Hasil (model, metrik, confusion matrix, daftar kesalahan) disimpan ke
folder `models/` dan `results/`.
"""
from __future__ import annotations

import joblib
import matplotlib

matplotlib.use("Agg")  # supaya bisa jalan tanpa layar

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from sklearn.pipeline import Pipeline

from src.data_utils import (
    ROOT_DIR,
    TARGET,
    download_data,
    get_splits,
    load_dataset,
    load_slang_dict,
    normalize_text,
)
from src.evaluation import (
    RESULTS_DIR,
    compute_metrics,
    error_table,
    plot_confusion_matrix,
    save_metrics,
)

MODEL_PATH = ROOT_DIR / "models" / "baseline_tfidf_lr.joblib"
C_GRID = [1, 5, 10, 20, 50]  # kekuatan regularisasi yang dicoba (dipilih di data validasi)


def build_pipeline(C: float) -> Pipeline:
    return Pipeline(
        [
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)),
            ("clf", LogisticRegression(C=C, class_weight="balanced", max_iter=2000)),
        ]
    )


def main() -> None:
    download_data()
    df = load_dataset()
    slang = load_slang_dict()

    train_df, val_df, test_df = get_splits(df)
    for part in (train_df, val_df, test_df):
        part["text_norm"] = part["text"].map(lambda t: normalize_text(t, slang))
    print(f"Train: {len(train_df)} | Val: {len(val_df)} | Test: {len(test_df)}")

    # 1) Pilih C terbaik memakai data VALIDASI
    best_c, best_f1 = None, -1.0
    for c in C_GRID:
        model = build_pipeline(c).fit(train_df["text_norm"], train_df[TARGET])
        f1 = compute_metrics(val_df[TARGET], model.predict(val_df["text_norm"]))["f1_macro"]
        print(f"C={c:<4} -> F1 macro (validasi) = {f1}")
        if f1 > best_f1:
            best_c, best_f1 = c, f1
    print(f"C terbaik: {best_c}")

    # 2) Latih ulang dengan C terbaik, lalu uji SEKALI di data TEST
    model = build_pipeline(best_c).fit(train_df["text_norm"], train_df[TARGET])
    y_pred = model.predict(test_df["text_norm"])
    y_prob = model.predict_proba(test_df["text_norm"])[:, 1]

    metrics = compute_metrics(test_df[TARGET], y_pred)
    metrics["best_C"] = best_c
    print("\n=== Hasil di data TEST ===")
    print(classification_report(test_df[TARGET], y_pred, target_names=["Bukan HS", "HS"]))
    print(metrics)

    # 3) Simpan semuanya
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    save_metrics("baseline", metrics)
    plot_confusion_matrix(
        test_df[TARGET], y_pred, "Baseline: TF-IDF + LR", RESULTS_DIR / "baseline_confusion_matrix.png"
    )
    errors = error_table(test_df, y_pred, y_prob)
    errors.to_csv(RESULTS_DIR / "baseline_errors.csv", index=False)
    print(f"Model disimpan di {MODEL_PATH}")
    print(f"{len(errors)} kesalahan disimpan di results/baseline_errors.csv")


if __name__ == "__main__":
    main()
