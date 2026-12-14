"""Train, ablate (S1 -> S5), and compare LogisticRegression vs LinearSVC on 4-intent dataset v2.

Ablation stages (evaluated strictly on the same validation set):
  - S1: Baseline TF-IDF Word(1-2), no augmentation, default weights
  - S2: + Train-only augmentation + class_weight="balanced"
  - S3: + SlangNormalizer + Word(1-2) & Char_wb(3-5) TF-IDF + Tuned C
  - S4: + Domain-Signal Feature Engineering (10 domain signals) + Tuned C
  - S5: + Optional OOS confidence/margin threshold tuning

Evaluation on the held-out test split is locked behind `--evaluate-test` and
runs ONLY on the single winning model selected on validation.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from ..intent_pipeline import ThresholdedIntentClassifier, build_feature_pipeline
from ..intents import INTENT_LABELS

AI_ENGINE_DIR = Path(__file__).resolve().parents[1]
DEFAULT_DATASET = AI_ENGINE_DIR / "data" / "intent" / "intent_dataset_v2.csv"
DEFAULT_MODEL_OUTPUT = AI_ENGINE_DIR / "model_assets" / "intent_model.joblib"
DEFAULT_REPORT_OUTPUT = AI_ENGINE_DIR / "model_assets" / "intent_comparison_report.json"


@dataclass(frozen=True)
class Row:
    question_id: str
    text: str
    intent: str
    original_intent: str
    paraphrase_group: str
    split: str
    data_origin: str
    source_dataset: str


def load_and_validate_dataset(path: Path) -> tuple[dict[str, list[Row]], str]:
    splits: dict[str, list[Row]] = {"train": [], "validation": [], "test": []}
    seen_ids: set[str] = set()
    seen_texts: set[str] = set()
    group_to_split: dict[str, str] = {}

    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        required = {
            "question_id",
            "text",
            "intent",
            "paraphrase_group",
            "split",
            "data_origin",
            "source_dataset",
        }
        if not required.issubset(reader.fieldnames or []):
            raise ValueError(f"{path}: kolom wajib tidak lengkap: {sorted(required)}")

        for item in reader:
            row = Row(
                question_id=item["question_id"].strip(),
                text=" ".join(item["text"].split()),
                intent=item["intent"].strip(),
                original_intent=(item.get("original_intent") or item["intent"]).strip(),
                paraphrase_group=item["paraphrase_group"].strip(),
                split=item["split"].strip(),
                data_origin=item["data_origin"].strip(),
                source_dataset=item["source_dataset"].strip(),
            )
            if row.intent not in INTENT_LABELS:
                raise ValueError(f"{row.question_id}: label intent tidak valid {row.intent!r}")
            if row.split not in splits:
                raise ValueError(f"{row.question_id}: split tidak valid {row.split!r}")
            if row.source_dataset == "ai_aug_v2" and row.split != "train":
                raise ValueError(f"{row.question_id}: baris augmentasi ditemukan di {row.split}")
            if row.question_id in seen_ids or row.text.casefold() in seen_texts:
                raise ValueError(f"{row.question_id}: ID atau teks duplikat")
            prev = group_to_split.setdefault(row.paraphrase_group, row.split)
            if prev != row.split:
                raise ValueError(f"Kebocoran paraphrase_group {row.paraphrase_group!r}")
            seen_ids.add(row.question_id)
            seen_texts.add(row.text.casefold())
            splits[row.split].append(row)

    for name, rows in splits.items():
        if not rows:
            raise ValueError(f"{path}: split {name} kosong.")

    sha256 = hashlib.sha256(path.read_bytes()).hexdigest()
    return splits, sha256


def evaluate_predictions(y_true: list[str], y_pred: list[str]) -> dict[str, Any]:
    labels = list(INTENT_LABELS)
    report_dict = classification_report(
        y_true, y_pred, labels=labels, output_dict=True, zero_division=0
    )
    cm = confusion_matrix(y_true, y_pred, labels=labels).tolist()
    per_class = {
        label: {
            "precision": round(float(report_dict[label]["precision"]), 4),
            "recall": round(float(report_dict[label]["recall"]), 4),
            "f1": round(float(report_dict[label]["f1-score"]), 4),
            "support": int(report_dict[label]["support"]),
        }
        for label in labels
    }
    return {
        "n": len(y_true),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "macro_f1": round(float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)), 4),
        "weighted_f1": round(float(f1_score(y_true, y_pred, labels=labels, average="weighted", zero_division=0)), 4),
        "per_class": per_class,
        "confusion_matrix": {"labels": labels, "matrix": cm},
    }


def make_model(
    model_family: str,
    *,
    use_slang: bool,
    use_char_ngrams: bool,
    use_domain_signals: bool,
    class_weight: str | None,
    c_value: float,
    oos_threshold: float | None = None,
) -> ThresholdedIntentClassifier:
    features = build_feature_pipeline(
        use_slang=use_slang,
        use_char_ngrams=use_char_ngrams,
        use_domain_signals=use_domain_signals,
        domain_weight=1.0,
        word_ngram_range=(1, 2),
        char_ngram_range=(3, 5),
        sublinear_tf=True,
    )
    if model_family == "logistic_regression":
        clf = LogisticRegression(C=c_value, class_weight=class_weight, max_iter=2000)
    elif model_family == "linear_svc":
        clf = LinearSVC(C=c_value, class_weight=class_weight, max_iter=5000, random_state=42)
    else:
        raise ValueError(f"Unknown model family: {model_family}")

    base_pipeline = Pipeline([("prep", features), ("clf", clf)])
    return ThresholdedIntentClassifier(estimator=base_pipeline, oos_threshold=oos_threshold)


def score_candidate(
    model: ThresholdedIntentClassifier,
    val_all: list[Row],
    val_ds: list[Row],
) -> dict[str, Any]:
    pred_all = list(model.predict([r.text for r in val_all]))
    pred_ds = list(model.predict([r.text for r in val_ds]))
    return {
        "validation_combined": evaluate_predictions([r.intent for r in val_all], pred_all),
        "validation_ds_only": evaluate_predictions([r.intent for r in val_ds], pred_ds),
    }


def selection_key(metrics: dict[str, Any]) -> tuple[float, float, float]:
    return (
        metrics["validation_combined"]["macro_f1"],
        metrics["validation_ds_only"]["macro_f1"],
        metrics["validation_combined"]["accuracy"],
    )


def format_cm_table(cm_dict: dict[str, Any]) -> str:
    labels = cm_dict["labels"]
    matrix = cm_dict["matrix"]
    short = [lbl[:12] for lbl in labels]
    corner = "true \\ pred"
    header = f"{corner:14s} | " + " | ".join(f"{s:12s}" for s in short)
    lines = [header, "-" * len(header)]
    for lbl, row in zip(labels, matrix, strict=True):
        lines.append(f"{lbl:14s} | " + " | ".join(f"{val:12d}" for val in row))
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Bandingkan TF-IDF + LogisticRegression vs TF-IDF + LinearSVC pada 4 intent."
    )
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--output-model", type=Path, default=DEFAULT_MODEL_OUTPUT)
    parser.add_argument("--output-report", type=Path, default=DEFAULT_REPORT_OUTPUT)
    parser.add_argument(
        "--evaluate-test",
        action="store_true",
        help="Evaluasi HANYA model pemenang pada split test tersisih.",
    )
    parser.add_argument("--predict", action="append", default=[], help="Contoh kalimat uji prediksi.")
    args = parser.parse_args()

    splits, sha256 = load_and_validate_dataset(args.dataset)
    train_all = splits["train"]
    train_no_aug = [r for r in train_all if r.source_dataset != "ai_aug_v2"]
    val_all = splits["validation"]
    val_ds = [r for r in val_all if r.source_dataset == "ds_intent_v1"]
    test_all = splits["test"]
    test_ds = [r for r in test_all if r.source_dataset == "ds_intent_v1"]

    n_val_all, n_val_ds = len(val_all), len(val_ds)
    n_test_all, n_test_ds = len(test_all), len(test_ds)

    print(f"Dataset: {args.dataset} (SHA-256: {sha256[:16]}...)")
    print(f"  Train (tanpa aug) : {len(train_no_aug)} -> {dict(Counter(r.intent for r in train_no_aug))}")
    print(f"  Train (+ aug v2)  : {len(train_all)} -> {dict(Counter(r.intent for r in train_all))}")
    print(f"  Validation (gab)  : {n_val_all} (DS murni: {n_val_ds})")
    print(f"  Test (tersisih)   : {n_test_all} (DS murni: {n_test_ds})\n")

    experiments: list[dict[str, Any]] = []
    fitted_candidates: dict[str, ThresholdedIntentClassifier] = {}

    def record_experiment(
        name: str,
        stage: str,
        model_family: str,
        train_rows: list[Row],
        config: dict[str, Any],
        model: ThresholdedIntentClassifier,
    ) -> dict[str, Any]:
        model.fit([r.text for r in train_rows], [r.intent for r in train_rows])
        metrics = score_candidate(model, val_all, val_ds)
        entry = {
            "name": name,
            "stage": stage,
            "model_family": model_family,
            "train_size": len(train_rows),
            "config": config,
            **metrics,
        }
        experiments.append(entry)
        fitted_candidates[name] = model
        return entry

    # Stage 1: Baseline (no augmentation, word TF-IDF 1-2, default weights)
    for fam, label in [("logistic_regression", "LogReg"), ("linear_svc", "LinearSVC")]:
        cfg = {
            "use_slang": False,
            "use_char_ngrams": False,
            "use_domain_signals": False,
            "class_weight": None,
            "C": 1.0,
            "oos_threshold": None,
            "augmented": False,
        }
        record_experiment(
            f"S1_{label}_Baseline_NoAug",
            "stage1_baseline",
            fam,
            train_no_aug,
            cfg,
            make_model(
                fam,
                use_slang=False,
                use_char_ngrams=False,
                use_domain_signals=False,
                class_weight=None,
                c_value=1.0,
            ),
        )

    # Stage 2: + Augmentation + Balanced class weights (word TF-IDF 1-2)
    for fam, label in [("logistic_regression", "LogReg"), ("linear_svc", "LinearSVC")]:
        cfg = {
            "use_slang": False,
            "use_char_ngrams": False,
            "use_domain_signals": False,
            "class_weight": "balanced",
            "C": 1.0,
            "oos_threshold": None,
            "augmented": True,
        }
        record_experiment(
            f"S2_{label}_Aug_Balanced",
            "stage2_aug_balanced",
            fam,
            train_all,
            cfg,
            make_model(
                fam,
                use_slang=False,
                use_char_ngrams=False,
                use_domain_signals=False,
                class_weight="balanced",
                c_value=1.0,
            ),
        )

    c_grids = {
        "logistic_regression": [0.5, 1.0, 2.0, 4.0, 8.0],
        "linear_svc": [0.25, 0.5, 1.0, 2.0, 4.0],
    }

    # Stage 3: + Slang Normalizer + Word+Char TF-IDF + Hyperparameter C tuning
    for fam, label in [("logistic_regression", "LogReg"), ("linear_svc", "LinearSVC")]:
        best_entry = None
        best_model = None
        for c_val in c_grids[fam]:
            model = make_model(
                fam,
                use_slang=True,
                use_char_ngrams=True,
                use_domain_signals=False,
                class_weight="balanced",
                c_value=c_val,
            )
            model.fit([r.text for r in train_all], [r.intent for r in train_all])
            metrics = score_candidate(model, val_all, val_ds)
            cand_entry = {
                "name": f"S3_{label}_Slang_WordChar",
                "stage": "stage3_slang_wordchar_tuned",
                "model_family": fam,
                "train_size": len(train_all),
                "config": {
                    "use_slang": True,
                    "use_char_ngrams": True,
                    "use_domain_signals": False,
                    "class_weight": "balanced",
                    "C": c_val,
                    "oos_threshold": None,
                    "augmented": True,
                },
                **metrics,
            }
            if best_entry is None or selection_key(cand_entry) > selection_key(best_entry):
                best_entry = cand_entry
                best_model = model
        assert best_entry is not None and best_model is not None
        experiments.append(best_entry)
        fitted_candidates[best_entry["name"]] = best_model

    # Stage 4: + Domain-Signal Feature Engineering (10 domain features) + Tuned C
    best_s4_by_family: dict[str, tuple[dict[str, Any], ThresholdedIntentClassifier]] = {}
    for fam, label in [("logistic_regression", "LogReg"), ("linear_svc", "LinearSVC")]:
        best_entry = None
        best_model = None
        for c_val in c_grids[fam]:
            model = make_model(
                fam,
                use_slang=True,
                use_char_ngrams=True,
                use_domain_signals=True,
                class_weight="balanced",
                c_value=c_val,
            )
            model.fit([r.text for r in train_all], [r.intent for r in train_all])
            metrics = score_candidate(model, val_all, val_ds)
            cand_entry = {
                "name": f"S4_{label}_DomainSignals",
                "stage": "stage4_domain_signals_tuned",
                "model_family": fam,
                "train_size": len(train_all),
                "config": {
                    "use_slang": True,
                    "use_char_ngrams": True,
                    "use_domain_signals": True,
                    "class_weight": "balanced",
                    "C": c_val,
                    "oos_threshold": None,
                    "augmented": True,
                },
                **metrics,
            }
            if best_entry is None or selection_key(cand_entry) > selection_key(best_entry):
                best_entry = cand_entry
                best_model = model
        assert best_entry is not None and best_model is not None
        experiments.append(best_entry)
        fitted_candidates[best_entry["name"]] = best_model
        best_s4_by_family[fam] = (best_entry, best_model)

    # Stage 5: + Optional OOS Confidence / Margin Fallback threshold tuning (on S4)
    threshold_grids = {
        "logistic_regression": [None, 0.35, 0.40, 0.45, 0.50],
        "linear_svc": [None, -0.30, -0.20, -0.10, 0.0, 0.10],
    }
    for fam, label in [("logistic_regression", "LogReg"), ("linear_svc", "LinearSVC")]:
        s4_entry, _ = best_s4_by_family[fam]
        c_val = s4_entry["config"]["C"]
        best_entry = None
        best_model = None
        for thr in threshold_grids[fam]:
            model = make_model(
                fam,
                use_slang=True,
                use_char_ngrams=True,
                use_domain_signals=True,
                class_weight="balanced",
                c_value=c_val,
                oos_threshold=thr,
            )
            model.fit([r.text for r in train_all], [r.intent for r in train_all])
            metrics = score_candidate(model, val_all, val_ds)
            cand_entry = {
                "name": f"S5_{label}_Domain_OOSThr",
                "stage": "stage5_oos_threshold",
                "model_family": fam,
                "train_size": len(train_all),
                "config": {
                    "use_slang": True,
                    "use_char_ngrams": True,
                    "use_domain_signals": True,
                    "class_weight": "balanced",
                    "C": c_val,
                    "oos_threshold": thr,
                    "augmented": True,
                },
                **metrics,
            }
            if best_entry is None or selection_key(cand_entry) > selection_key(best_entry):
                best_entry = cand_entry
                best_model = model
        assert best_entry is not None and best_model is not None
        experiments.append(best_entry)
        fitted_candidates[best_entry["name"]] = best_model

    # Print full validation comparison table with dynamic split counts
    print("=== PERBANDINGAN MODEL PADA VALIDATION SET ===")
    header = (
        f"{'Eksperimen':30s} | {'C':>4s} | {'OOS_Thr':>7s} | "
        f"{f'Val({n_val_all}) Acc':>11s} | {f'Val({n_val_all}) MF1':>11s} | "
        f"{f'Val DS({n_val_ds}) Acc':>14s} | {f'Val DS({n_val_ds}) MF1':>14s}"
    )
    print(header)
    print("-" * len(header))
    for exp in experiments:
        vc = exp["validation_combined"]
        vd = exp["validation_ds_only"]
        thr_str = "None" if exp["config"]["oos_threshold"] is None else f"{exp['config']['oos_threshold']:.2f}"
        print(
            f"{exp['name']:30s} | {exp['config']['C']:4.2f} | {thr_str:>7s} | "
            f"{vc['accuracy']:11.4f} | {vc['macro_f1']:11.4f} | "
            f"{vd['accuracy']:14.4f} | {vd['macro_f1']:14.4f}"
        )

    # Select winning model strictly from validation
    winner_entry = max(experiments, key=selection_key)
    winner_model = fitted_candidates[winner_entry["name"]]
    print(
        f"\nModel terpilih (berdasarkan Validation Macro-F1): {winner_entry['name']} "
        f"(Val({n_val_all}) Macro-F1={winner_entry['validation_combined']['macro_f1']:.4f}, "
        f"Val DS({n_val_ds}) Macro-F1={winner_entry['validation_ds_only']['macro_f1']:.4f})"
    )

    # Print validation per-class & misclassifications for winner
    val_preds = list(winner_model.predict([r.text for r in val_all]))
    print(f"\n--- Per-Class Validation (Gabungan, n={n_val_all}) ---")
    for lbl, stats in winner_entry["validation_combined"]["per_class"].items():
        print(
            f"  {lbl:15s}: P={stats['precision']:.3f} R={stats['recall']:.3f} "
            f"F1={stats['f1']:.3f} (n={stats['support']})"
        )
    print(f"\nConfusion Matrix Validation (Gabungan, n={n_val_all}):")
    print(format_cm_table(winner_entry["validation_combined"]["confusion_matrix"]))

    val_errors = [
        {"question_id": r.question_id, "source": r.source_dataset, "true": r.intent, "pred": p, "text": r.text}
        for r, p in zip(val_all, val_preds, strict=True)
        if r.intent != p
    ]
    if val_errors:
        print(f"\nKesalahan prediksi di Validation ({len(val_errors)}/{n_val_all}):")
        for err in val_errors:
            print(f"  [{err['question_id']} | {err['true']} -> {err['pred']}] {err['text']}")

    # Save winning model artifact
    args.output_model.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(winner_model, args.output_model)
    reloaded = joblib.load(args.output_model)
    assert list(reloaded.predict(["Ada batik sutra warna biru?"])) == list(
        winner_model.predict(["Ada batik sutra warna biru?"])
    )
    print(f"\nArtefak model pemenang tersimpan & terverifikasi di: {args.output_model}")

    # Optional locked test evaluation
    test_results: dict[str, Any] | None = None
    if args.evaluate_test:
        test_preds_all = list(reloaded.predict([r.text for r in test_all]))
        test_preds_ds = list(reloaded.predict([r.text for r in test_ds]))
        eval_test_all = evaluate_predictions([r.intent for r in test_all], test_preds_all)
        eval_test_ds = evaluate_predictions([r.intent for r in test_ds], test_preds_ds)
        test_errors = [
            {"question_id": r.question_id, "source": r.source_dataset, "true": r.intent, "pred": p, "text": r.text}
            for r, p in zip(test_all, test_preds_all, strict=True)
            if r.intent != p
        ]
        test_results = {
            "model_name": winner_entry["name"],
            "test_combined": eval_test_all,
            "test_ds_only": eval_test_ds,
            "misclassified_count": len(test_errors),
            "misclassified": test_errors,
        }

        print("\n=== EVALUASI AKHIR PADA TEST SET TERSISIH (MODEL TERPILIH) ===")
        print(
            f"  Test Gabungan (n={n_test_all}): "
            f"Accuracy={eval_test_all['accuracy']:.4f} | Macro-F1={eval_test_all['macro_f1']:.4f} | "
            f"Weighted-F1={eval_test_all['weighted_f1']:.4f}"
        )
        for lbl, stats in eval_test_all["per_class"].items():
            print(
                f"    {lbl:15s}: P={stats['precision']:.3f} R={stats['recall']:.3f} "
                f"F1={stats['f1']:.3f} (n={stats['support']})"
            )
        print(f"\nConfusion Matrix Test Gabungan (n={n_test_all}):")
        print(format_cm_table(eval_test_all["confusion_matrix"]))

        print(
            f"\n  Test DS Murni (n={n_test_ds}): "
            f"Accuracy={eval_test_ds['accuracy']:.4f} | Macro-F1={eval_test_ds['macro_f1']:.4f} | "
            f"Weighted-F1={eval_test_ds['weighted_f1']:.4f}"
        )
        for lbl, stats in eval_test_ds["per_class"].items():
            print(
                f"    {lbl:15s}: P={stats['precision']:.3f} R={stats['recall']:.3f} "
                f"F1={stats['f1']:.3f} (n={stats['support']})"
            )
        if test_errors:
            print(f"\nKesalahan prediksi di Test ({len(test_errors)}/{n_test_all}):")
            for err in test_errors:
                print(f"  [{err['question_id']} | {err['true']} -> {err['pred']}] {err['text']}")

    if args.predict:
        print("\n=== UJI PREDIKSI SAMPLE ===")
        for q, detail in zip(args.predict, reloaded.predict_with_scores(args.predict), strict=True):
            print(f"  {q!r} -> {detail}")

    report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "environment": {
            "python": platform.python_version(),
            "scikit_learn": sklearn.__version__,
            "joblib": joblib.__version__,
        },
        "dataset": {
            "path": str(args.dataset.relative_to(AI_ENGINE_DIR.parent)).replace("\\", "/"),
            "sha256": sha256,
            "train_no_aug_counts": dict(Counter(r.intent for r in train_no_aug)),
            "train_full_counts": dict(Counter(r.intent for r in train_all)),
            "validation_combined_counts": dict(Counter(r.intent for r in val_all)),
            "validation_ds_counts": dict(Counter(r.intent for r in val_ds)),
            "test_combined_counts": dict(Counter(r.intent for r in test_all)),
            "test_ds_counts": dict(Counter(r.intent for r in test_ds)),
        },
        "experiments_validation": experiments,
        "selected_model": {
            "name": winner_entry["name"],
            "model_family": winner_entry["model_family"],
            "config": winner_entry["config"],
            "artifact_path": str(args.output_model.relative_to(AI_ENGINE_DIR.parent)).replace("\\", "/"),
            "validation_combined": winner_entry["validation_combined"],
            "validation_ds_only": winner_entry["validation_ds_only"],
            "validation_misclassified": val_errors,
        },
        "test_evaluation": test_results,
    }
    args.output_report.parent.mkdir(parents=True, exist_ok=True)
    args.output_report.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nLaporan perbandingan tersimpan di: {args.output_report}")


if __name__ == "__main__":
    main()
