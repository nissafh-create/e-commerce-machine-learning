from pathlib import Path
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import ConfusionMatrixDisplay, classification_report, confusion_matrix
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from app.text_utils import clean_text

# --- Paths configuration ---
BASE_DIR = Path(__file__).resolve().parent
DATASET_PATH = BASE_DIR / "dataset_sentiment_ecommerce" / "textes.csv"
MODELS_DIR = BASE_DIR / "models"
MODELS_DIR.mkdir(parents=True, exist_ok=True)
MODEL_SAVE_PATH = MODELS_DIR / "sentiment_model.joblib"
CM_IMAGE_PATH = MODELS_DIR / "confusion_matrix.png"


def load_dataset() -> pd.DataFrame:
    # --- Load data ---
    df = pd.read_csv(DATASET_PATH)
    df["cleaned_text"] = df["texte"].apply(clean_text)
    return df


def build_pipeline() -> Pipeline:
    # --- Build sklearn Pipeline (TF-IDF + Logistic Regression) ---
    return Pipeline([
        # TF (term frequency): how often the word appears in this review
        # IDF (inverse document frequency): how rare the word is across all reviews. A word in every review ("produit") gets a low weight.
        # A rare, telling word ("inutilisable") gets a high weight.

        # The pipeline first converts text to TF-IDF numbers (word importance, including word pairs),
        # then a logistic regression uses them to predict the sentiment class with a probability."
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2))), # turns text into numbers
        ("clf", LogisticRegression(random_state=42, max_iter=1000)) # learns from numbers to make predictions
    ])


def evaluate_split_and_cv(df: pd.DataFrame) -> None:
    X = df["cleaned_text"]
    y = df["sentiment_ref"]

    print("=" * 60)
    print("STEP 1: EVALUATION ON 80/20 STRATIFIED TRAIN/TEST SPLIT")
    print("=" * 60)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    pipeline = build_pipeline()
    pipeline.fit(X_train, y_train)
    y_pred = pipeline.predict(X_test)

    print("\nClassification Report (Test Set):")
    report = classification_report(y_test, y_pred, zero_division=0)
    print(report)
    # Save to file:
    with open(MODELS_DIR / "classification_report.txt", "w", encoding="utf-8") as f:
        f.write(report)

    cm = confusion_matrix(y_test, y_pred, labels=pipeline.classes_)
    print("Confusion Matrix:")
    print(cm)

    # Save confusion matrix plot
    fig, ax = plt.subplots(figsize=(6, 5))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=pipeline.classes_)
    disp.plot(cmap="Blues", ax=ax)
    plt.title("Confusion Matrix (80/20 Split)")
    plt.tight_layout()
    plt.savefig(CM_IMAGE_PATH, dpi=150)
    plt.close()
    print(f"\nSaved confusion matrix plot to: {CM_IMAGE_PATH}")

    # --- Stratified 4-Fold Cross Validation ---
    print("\n" + "=" * 60)
    print("STEP 2: STRATIFIED 4-FOLD CROSS-VALIDATION (ON FULL DATASET)")
    print("=" * 60)

    # What does "Stratified" mean? It ensures that each of the 4 groups has an equal mix of classes 
    # (exactly 2 positif, 2 negatif, and 2 neutre in each fold).
    cv = StratifiedKFold(n_splits=4, shuffle=True, random_state=42)
    scoring = ["accuracy", "f1_macro"]
    cv_results = cross_validate(build_pipeline(), X, y, cv=cv, scoring=scoring)

    # np.std (Standard Deviation): How much the score jumped around between rounds. 
    # A low std means the model is consistent.
    acc_mean = np.mean(cv_results["test_accuracy"])
    acc_std = np.std(cv_results["test_accuracy"])
    f1_mean = np.mean(cv_results["test_f1_macro"])
    f1_std = np.std(cv_results["test_f1_macro"])

    print(f"Logistic Regression - 4-Fold CV Accuracy: {acc_mean:.3f} (+/- {acc_std:.3f})")
    print(f"Logistic Regression - 4-Fold CV Macro-F1: {f1_mean:.3f} (+/- {f1_std:.3f})")

    # --- Optional comparison with LinearSVC ---
    print("\n" + "=" * 60)
    print("STEP 3: COMPARISON WITH LINEAR SVC")
    print("=" * 60)
    svm_pipeline = Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2))),
        ("clf", LinearSVC(random_state=42, max_iter=2000, dual="auto"))
    ])
    svm_cv = cross_validate(svm_pipeline, X, y, cv=cv, scoring=scoring)
    print(f"LinearSVC           - 4-Fold CV Accuracy: {np.mean(svm_cv['test_accuracy']):.3f} (+/- {np.std(svm_cv['test_accuracy']):.3f})")
    print(f"LinearSVC           - 4-Fold CV Macro-F1: {np.mean(svm_cv['test_f1_macro']):.3f} (+/- {np.std(svm_cv['test_f1_macro']):.3f})")
    print("\nDecision: Logistic Regression is retained because it provides calibrated probability outputs (confidence).")


def print_top_words_per_class(pipeline: Pipeline) -> None:
    # --- Top predictive words per class ---
    print("\n" + "=" * 60)
    print("TOP PREDICTIVE WORDS PER CLASS")
    print("=" * 60)
    vectorizer: TfidfVectorizer = pipeline.named_steps["tfidf"]
    clf: LogisticRegression = pipeline.named_steps["clf"]
    feature_names = np.array(vectorizer.get_feature_names_out())

    for class_idx, class_label in enumerate(clf.classes_):
        top_indices = np.argsort(clf.coef_[class_idx])[-5:][::-1]
        top_features = feature_names[top_indices]
        print(f"Class '{class_label}': {', '.join(top_features)}")


def train_and_save_final_model(df: pd.DataFrame) -> None:
    # --- Retrain final model on all 24 texts and save ---
    print("\n" + "=" * 60)
    print("TRAINING FINAL PIPELINE ON ALL 24 TEXTS")
    print("=" * 60)
    final_pipeline = build_pipeline()
    final_pipeline.fit(df["cleaned_text"], df["sentiment_ref"])
    joblib.dump(final_pipeline, MODEL_SAVE_PATH)
    print(f"Final model successfully saved to: {MODEL_SAVE_PATH}")

    print_top_words_per_class(final_pipeline)


if __name__ == "__main__":
    dataset_df = load_dataset()
    print(f"Loaded {len(dataset_df)} samples from {DATASET_PATH}")
    evaluate_split_and_cv(dataset_df)
    train_and_save_final_model(dataset_df)
