"""
calibrate_svm.py
================
Platt Scaling calibration for the MobileNetV2 + ConvNeXt + Polynomial SVM.

BACKGROUND
----------
The SVM decision_function() returns scores that measure distance from
the decision boundary — not probabilities. The current pipeline converts
them with softmax, which produces numbers that look like probabilities
but are systematically miscalibrated (SVM scores tend to cluster near
0 or 1, making the model appear overconfident).

Platt Scaling fixes this by fitting a logistic regression on top of
the SVM decision scores using the VALIDATION set. This maps raw scores
to properly calibrated probabilities.

HOW IT WORKS
------------
For each class c (one-vs-rest):
  1. Get decision_function scores for the validation set  → shape (N,)
  2. Fit LogisticRegression(scores, is_class_c)           → Platt calibrator
  3. At inference, apply each calibrator and re-normalise → calibrated probs

WHAT THIS SCRIPT PRODUCES
--------------------------
  results/final/final_model/platt_calibrators.joblib
      Dictionary: { "EUS": LogReg, "gill": LogReg, "healthy": LogReg, "red_spot": LogReg }

  results/final/calibration/
      ece_before.json          — ECE / MCE / Brier score BEFORE calibration
      ece_after.json           — ECE / MCE / Brier score AFTER calibration
      reliability_before.png   — reliability diagram before
      reliability_after.png    — reliability diagram after
      calibration_summary.json — combined comparison table

USAGE
-----
  python src/calibrate_svm.py

The script uses the VALIDATION features (never the test set) for fitting.
Final evaluation metrics are computed on the TEST set.

IMPORTANT
---------
Run from the project root:
  cd e:\\main\\MainProject
  python src/calibrate_svm.py
"""

import os
import json
import warnings
import numpy as np
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from pathlib import Path
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import label_binarize
from sklearn.metrics import brier_score_loss

warnings.filterwarnings("ignore")


# =====================================================================
# PATHS
# =====================================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent
FEATURE_DIR  = PROJECT_ROOT / "results" / "features"
FINAL_DIR    = PROJECT_ROOT / "results" / "final" / "final_model"
OUTPUT_DIR   = PROJECT_ROOT / "results" / "final" / "calibration"

SVM_PATH     = FINAL_DIR / "mobilenetv2_convnext_polynomial_svm.joblib"
CALIB_PATH   = FINAL_DIR / "platt_calibrators.joblib"

CLASS_NAMES  = ["EUS", "gill", "healthy", "red_spot"]
NUM_CLASSES  = len(CLASS_NAMES)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# =====================================================================
# HELPERS — load pre-extracted fused features
# =====================================================================

def _load_fused(split: str):
    """
    Build the 2048-d fused feature matrix by concatenating the
    per-split MobileNetV2 (1280-d) and ConvNeXt (768-d) npz files.

    The pre-saved fused_*.npz files contain a 1792-d fusion from an
    earlier experiment and do NOT match the SVM's expected 2048-d input,
    so we always fuse from the individual files here.

    Returns X (N, 2048), y (N,) as int labels.
    """
    mob_path = FEATURE_DIR / f"mobilenet_{split}.npz"
    cnx_path = FEATURE_DIR / f"convnext_{split}.npz"

    mob_data = np.load(str(mob_path), allow_pickle=True)
    cnx_data = np.load(str(cnx_path), allow_pickle=True)

    X_mob = _pick_array(mob_data, ndim=2, min_cols=100).astype(np.float32)
    X_cnx = _pick_array(cnx_data, ndim=2, min_cols=100).astype(np.float32)
    y     = _pick_labels(mob_data).astype(np.int64)

    X = np.concatenate([X_mob, X_cnx], axis=1)   # (N, 2048)

    assert X.shape[1] == 2048, (
        f"Expected 2048-d fused features for '{split}', got {X.shape[1]}. "
        f"MobileNet={X_mob.shape[1]}, ConvNeXt={X_cnx.shape[1]}"
    )
    return X, y


def _pick_array(data, ndim: int, min_cols: int):
    """Return the first 2-D numeric array with >= min_cols columns."""
    for key in data.keys():
        v = np.asarray(data[key])
        if v.ndim == ndim and np.issubdtype(v.dtype, np.number) and v.shape[-1] >= min_cols:
            return v
    raise ValueError(f"No suitable array found (ndim={ndim}, min_cols={min_cols}).")


def _pick_labels(data):
    """Return 1-D integer label array from an npz file."""
    # First look for 1-D array
    for key in data.keys():
        v = np.asarray(data[key])
        if v.ndim == 1:
            return _to_int_labels(v)
    # Fallback: one-hot
    for key in data.keys():
        v = np.asarray(data[key])
        if v.ndim == 2 and v.shape[1] == NUM_CLASSES:
            return np.argmax(v, axis=1).astype(np.int64)
    raise ValueError("No label array found.")


def _to_int_labels(arr):
    if arr.dtype.kind in ("U", "S", "O"):
        mapping = {"eus": 0, "gill": 1, "healthy": 2, "red_spot": 3,
                   "gill disease": 1, "red spot": 3, "red spot disease": 3}
        return np.array([mapping[str(v).strip().lower()] for v in arr], dtype=np.int64)
    return arr.astype(np.int64)


# =====================================================================
# CALIBRATION METRICS
# =====================================================================

def expected_calibration_error(y_true_bin, y_prob, n_bins=10):
    """
    Compute ECE and MCE for a single class (binary).

    ECE  = Σ_b (|B_b| / N) * |acc(B_b) - conf(B_b)|
    MCE  = max_b |acc(B_b) - conf(B_b)|

    Returns: ece, mce, bin_data (for reliability diagram)
    """
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    bin_lowers = bins[:-1]
    bin_uppers = bins[1:]

    ece = 0.0
    mce = 0.0
    bin_data = []

    N = len(y_true_bin)
    for lo, hi in zip(bin_lowers, bin_uppers):
        mask = (y_prob > lo) & (y_prob <= hi)
        if mask.sum() == 0:
            bin_data.append({"conf": (lo + hi) / 2, "acc": None, "count": 0})
            continue
        acc  = float(y_true_bin[mask].mean())
        conf = float(y_prob[mask].mean())
        gap  = abs(acc - conf)
        ece += (mask.sum() / N) * gap
        mce  = max(mce, gap)
        bin_data.append({"conf": conf, "acc": acc, "count": int(mask.sum())})

    return float(ece), float(mce), bin_data


def multiclass_ece(y_true, probs, n_bins=10):
    """
    Macro-averaged ECE across all classes (one-vs-rest).
    Also returns per-class Brier score.
    """
    y_bin = label_binarize(y_true, classes=list(range(NUM_CLASSES)))
    ece_list, mce_list, brier_list = [], [], []
    all_bin_data = {}

    for i, cls in enumerate(CLASS_NAMES):
        ece, mce, bin_data = expected_calibration_error(y_bin[:, i], probs[:, i], n_bins)
        brier = brier_score_loss(y_bin[:, i], probs[:, i])
        ece_list.append(ece)
        mce_list.append(mce)
        brier_list.append(brier)
        all_bin_data[cls] = bin_data

    return {
        "macro_ece":        round(float(np.mean(ece_list)),   4),
        "macro_mce":        round(float(np.mean(mce_list)),   4),
        "macro_brier":      round(float(np.mean(brier_list)), 4),
        "per_class_ece":    {c: round(e, 4) for c, e in zip(CLASS_NAMES, ece_list)},
        "per_class_mce":    {c: round(m, 4) for c, m in zip(CLASS_NAMES, mce_list)},
        "per_class_brier":  {c: round(b, 4) for c, b in zip(CLASS_NAMES, brier_list)},
        "bin_data":         all_bin_data,
    }


# =====================================================================
# SOFTMAX (current baseline)
# =====================================================================

def softmax(scores):
    """Current approach: softmax over SVM decision scores."""
    e = np.exp(scores - scores.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


# =====================================================================
# PLATT CALIBRATION
# =====================================================================

def fit_platt_calibrators(svm, X_val, y_val):
    """
    Fit one LogisticRegression per class (one-vs-rest) on the
    SVM decision scores from the validation set.

    Returns: dict { class_name: fitted_LogisticRegression }
    """
    print("\n" + "=" * 60)
    print("FITTING PLATT CALIBRATORS (validation set)")
    print("=" * 60)

    decision_scores = svm.decision_function(X_val)   # (N, 4)
    y_bin = label_binarize(y_val, classes=list(range(NUM_CLASSES)))

    calibrators = {}
    for i, cls in enumerate(CLASS_NAMES):
        scores_i = decision_scores[:, i].reshape(-1, 1)
        cal = LogisticRegression(
            solver="lbfgs",
            max_iter=1000,
            random_state=42,
        )
        cal.fit(scores_i, y_bin[:, i])
        calibrators[cls] = cal
        print(f"  Fitted calibrator for class '{cls}': "
              f"coef={cal.coef_[0][0]:.4f}, intercept={cal.intercept_[0]:.4f}")

    return calibrators


def apply_calibration(svm, calibrators, X):
    """
    Apply fitted Platt calibrators to produce calibrated probabilities.
    Returns array of shape (N, 4), rows sum to 1.
    """
    decision_scores = svm.decision_function(X)   # (N, 4)
    cal_probs = np.zeros((len(X), NUM_CLASSES), dtype=np.float64)

    for i, cls in enumerate(CLASS_NAMES):
        scores_i = decision_scores[:, i].reshape(-1, 1)
        cal_probs[:, i] = calibrators[cls].predict_proba(scores_i)[:, 1]

    # Re-normalise so rows sum to 1
    row_sums = cal_probs.sum(axis=1, keepdims=True)
    cal_probs = cal_probs / np.where(row_sums == 0, 1, row_sums)
    return cal_probs


def apply_calibration_single(svm, calibrators, x_single):
    """
    Calibrate a single sample.
    x_single: shape (1, 2048)
    Returns: dict { class_name: calibrated_probability }
    """
    probs = apply_calibration(svm, calibrators, x_single)
    return {CLASS_NAMES[i]: round(float(probs[0, i]), 4) for i in range(NUM_CLASSES)}


# =====================================================================
# RELIABILITY DIAGRAM
# =====================================================================

def plot_reliability_diagram(metrics: dict, title: str, save_path: str):
    """
    Plot reliability diagram (expected calibration).
    One subplot per class.
    """
    fig, axes = plt.subplots(1, NUM_CLASSES, figsize=(5 * NUM_CLASSES, 5))
    fig.suptitle(title, fontsize=14, fontweight="bold")

    for i, cls in enumerate(CLASS_NAMES):
        ax = axes[i]
        bin_data = metrics["bin_data"][cls]
        confs = [b["conf"] for b in bin_data if b["acc"] is not None]
        accs  = [b["acc"]  for b in bin_data if b["acc"] is not None]

        ax.plot([0, 1], [0, 1], "k--", label="Perfect calibration", linewidth=1)
        ax.bar(confs, accs, width=0.09, alpha=0.7, color="steelblue",
               align="center", label="Model")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_xlabel("Mean predicted probability")
        ax.set_ylabel("Fraction of positives")
        ece = metrics["per_class_ece"][cls]
        ax.set_title(f"{cls}\nECE = {ece:.4f}")
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {save_path}")


# =====================================================================
# MAIN
# =====================================================================

def main():
    print()
    print("=" * 60)
    print("PLATT SCALING CALIBRATION")
    print("AquaScan — MobileNetV2 + ConvNeXt + Polynomial SVM")
    print("=" * 60)

    # ------------------------------------------------------------------
    # 1. Load SVM
    # ------------------------------------------------------------------
    print(f"\nLoading SVM from:\n  {SVM_PATH}")
    bundle = joblib.load(str(SVM_PATH))
    svm = bundle["svm"] if isinstance(bundle, dict) else bundle
    print(f"  SVM type   : {type(svm).__name__}")
    print(f"  Kernel     : {getattr(svm, 'kernel', 'unknown')}")
    print(f"  Degree     : {getattr(svm, 'degree', 'N/A')}")

    # ------------------------------------------------------------------
    # 2. Load validation and test features
    # ------------------------------------------------------------------
    print("\nLoading validation features (for calibration fitting)...")
    X_val, y_val = _load_fused("validation")
    print(f"  X_val : {X_val.shape}, y_val : {y_val.shape}")

    print("Loading test features (for final evaluation)...")
    X_test, y_test = _load_fused("test")
    print(f"  X_test: {X_test.shape}, y_test: {y_test.shape}")

    # ------------------------------------------------------------------
    # 3. Baseline: softmax over decision scores (current approach)
    # ------------------------------------------------------------------
    print("\n" + "=" * 60)
    print("EVALUATING BASELINE (softmax over decision scores)")
    print("=" * 60)

    test_decision = svm.decision_function(X_test)
    probs_before  = softmax(test_decision)

    metrics_before = multiclass_ece(y_test, probs_before)
    print(f"  Macro ECE   : {metrics_before['macro_ece']:.4f}")
    print(f"  Macro MCE   : {metrics_before['macro_mce']:.4f}")
    print(f"  Macro Brier : {metrics_before['macro_brier']:.4f}")
    print("  Per-class ECE:")
    for cls, v in metrics_before["per_class_ece"].items():
        print(f"    {cls:<12}: {v:.4f}")

    plot_reliability_diagram(
        metrics_before,
        "Reliability Diagram — Before Calibration (Softmax)",
        str(OUTPUT_DIR / "reliability_before.png"),
    )

    # ------------------------------------------------------------------
    # 4. Fit Platt calibrators on validation set
    # ------------------------------------------------------------------
    calibrators = fit_platt_calibrators(svm, X_val, y_val)

    # ------------------------------------------------------------------
    # 5. Apply calibration to test set
    # ------------------------------------------------------------------
    print("\n" + "=" * 60)
    print("EVALUATING AFTER PLATT CALIBRATION")
    print("=" * 60)

    probs_after = apply_calibration(svm, calibrators, X_test)
    metrics_after = multiclass_ece(y_test, probs_after)

    print(f"  Macro ECE   : {metrics_after['macro_ece']:.4f}")
    print(f"  Macro MCE   : {metrics_after['macro_mce']:.4f}")
    print(f"  Macro Brier : {metrics_after['macro_brier']:.4f}")
    print("  Per-class ECE:")
    for cls, v in metrics_after["per_class_ece"].items():
        print(f"    {cls:<12}: {v:.4f}")

    plot_reliability_diagram(
        metrics_after,
        "Reliability Diagram — After Platt Calibration",
        str(OUTPUT_DIR / "reliability_after.png"),
    )

    # ------------------------------------------------------------------
    # 6. Summary comparison
    # ------------------------------------------------------------------
    print("\n" + "=" * 60)
    print("CALIBRATION IMPROVEMENT SUMMARY")
    print("=" * 60)
    ece_imp   = metrics_before["macro_ece"]   - metrics_after["macro_ece"]
    mce_imp   = metrics_before["macro_mce"]   - metrics_after["macro_mce"]
    brier_imp = metrics_before["macro_brier"] - metrics_after["macro_brier"]

    print(f"  ECE   : {metrics_before['macro_ece']:.4f} → {metrics_after['macro_ece']:.4f}"
          f"  (↓ {ece_imp:.4f})")
    print(f"  MCE   : {metrics_before['macro_mce']:.4f} → {metrics_after['macro_mce']:.4f}"
          f"  (↓ {mce_imp:.4f})")
    print(f"  Brier : {metrics_before['macro_brier']:.4f} → {metrics_after['macro_brier']:.4f}"
          f"  (↓ {brier_imp:.4f})")

    # ------------------------------------------------------------------
    # 7. Save calibrators
    # ------------------------------------------------------------------
    joblib.dump(calibrators, str(CALIB_PATH))
    print(f"\n[SAVED] Platt calibrators -> {CALIB_PATH}")

    # ------------------------------------------------------------------
    # 8. Save metrics to JSON first, then copy everything to static folder
    # ------------------------------------------------------------------
    def _strip_bin(m):
        """Remove bin_data from metrics dict for clean JSON output."""
        return {k: v for k, v in m.items() if k != "bin_data"}

    summary = {
        "before_calibration": _strip_bin(metrics_before),
        "after_calibration":  _strip_bin(metrics_after),
        "improvement": {
            "ece_reduction":   round(ece_imp,   4),
            "mce_reduction":   round(mce_imp,   4),
            "brier_reduction": round(brier_imp, 4),
        },
        "calibration_method": "Platt Scaling (LogisticRegression, one-vs-rest)",
        "fitted_on":          "validation set",
        "evaluated_on":       "test set",
        "n_val":              int(len(X_val)),
        "n_test":             int(len(X_test)),
    }

    summary_path = OUTPUT_DIR / "calibration_summary.json"
    with open(str(summary_path), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    with open(str(OUTPUT_DIR / "ece_before.json"), "w") as f:
        json.dump(_strip_bin(metrics_before), f, indent=2)

    with open(str(OUTPUT_DIR / "ece_after.json"), "w") as f:
        json.dump(_strip_bin(metrics_after), f, indent=2)

    print(f"[SAVED] Calibration summary -> {summary_path}")

    # ------------------------------------------------------------------
    # 9. Copy everything to backend static folder
    # ------------------------------------------------------------------
    import shutil
    static_calib_dir = (
        PROJECT_ROOT / "webapp" / "backend" / "static" / "research" / "calibration"
    )
    static_calib_dir.mkdir(parents=True, exist_ok=True)

    for fname in ("reliability_before.png", "reliability_after.png", "calibration_summary.json"):
        src_f = OUTPUT_DIR / fname
        dst_f = static_calib_dir / fname
        if src_f.exists():
            shutil.copy2(str(src_f), str(dst_f))
            print(f"[COPIED] {fname} -> {dst_f}")

    # ------------------------------------------------------------------
    # 10. Final confirmation
    # ------------------------------------------------------------------
    print("\n" + "=" * 60)
    print("CALIBRATION COMPLETE")
    print("=" * 60)
    print(f"Calibrators saved to: {CALIB_PATH}")
    print(f"Reports saved to    : {OUTPUT_DIR}")
    print()
    print("Next step: run the web app — inference.py will automatically")
    print("load the calibrators and return calibrated probabilities.")
    print("=" * 60)


if __name__ == "__main__":
    main()
