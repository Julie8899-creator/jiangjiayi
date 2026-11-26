"""Read the specified case report and model follow-up mortality in the UCI cohort."""

import argparse
import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pypdf import PdfReader
from scipy.stats import false_discovery_control, fisher_exact, ttest_ind
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    RocCurveDisplay,
    accuracy_score,
    brier_score_loss,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler


HERE = Path(__file__).resolve().parent
PDF_NAME = "A case of portal vein recanalization and symptomatic heart failure.pdf"
TARGET = "DEATH_EVENT"
SEED = 42
THRESHOLD = 0.5
TEST_FRACTION = 0.20
CV_FOLDS = 5
LOG_FIELDS = ["creatinine_phosphokinase", "serum_creatinine"]
OTHER_CONTINUOUS = ["age", "ejection_fraction", "platelets", "serum_sodium"]
CONTINUOUS = OTHER_CONTINUOUS + LOG_FIELDS
BINARY = ["anaemia", "diabetes", "high_blood_pressure", "sex", "smoking"]
FEATURES = CONTINUOUS + BINARY
COHORT_COLUMNS = FEATURES + ["time", TARGET]
EXAMPLE_PATIENT = {
    "age": 68,
    "anaemia": 1,
    "creatinine_phosphokinase": 220,
    "diabetes": 0,
    "ejection_fraction": 30,
    "high_blood_pressure": 1,
    "platelets": 230000,
    "serum_creatinine": 1.6,
    "serum_sodium": 134,
    "sex": 1,
    "smoking": 0,
}


def read_case_report(path):
    """Extract documented values with page references for this particular PDF."""
    pages = [page.extract_text() or "" for page in PdfReader(path).pages]
    if len(pages) != 4 or "10.3760/cma.j.cn501113-20200214-00046" not in pages[0]:
        raise ValueError("The PDF does not match the specified four-page case report.")

    def find(pattern, page):
        match = re.search(pattern, pages[page - 1])
        if match is None:
            raise ValueError(f"Expected case information is missing from PDF page {page}.")
        return match

    demographics = find(r"患者(女性|男性)\s*[，,]\s*(\d+)\s*岁", 1)
    haemoglobin = find(r"血红蛋白\s*(\d+)\s*g/L", 2)
    find("实验室检查主要是贫血", 2)
    followup = find(r"随\s*访至今\s*(\d+)\s*年余", 2)
    find(r"没有再出现\s*心功能不全的表现", 2)
    clinical_text = re.split(r"^\s*讨\s*论\s*$", pages[1], maxsplit=1, flags=re.MULTILINE)[0]
    bnp = re.findall(r"BNP\s*(?:降至\s*)?(\d+(?:[ \t]\d{3})*)\s*ng/L", clinical_text)
    if len(bnp) != 3:
        raise ValueError("Expected three BNP results on PDF page 2.")
    platelets = find(r"血小板计数\s*(\d+)\s*×\s*10\s*9\s*/L", 3)

    return {
        "file": path.name,
        "pdf_pages": len(pages),
        "reported_patients": 1,
        "demographics": {"age_years": int(demographics[2]), "sex": demographics[1], "pdf_page": 1},
        "anaemia": {"documented": True, "initial_haemoglobin_g_L": int(haemoglobin[1]), "pdf_page": 2},
        "platelets": {"value_in_1e9_per_L": int(platelets[1]), "pdf_page": 3},
        "bnp_ng_L": {"values_in_report_order": [int("".join(value.split())) for value in bnp],
                     "pdf_page": 2},
        "follow_up": {"reported_years_exceeded": int(followup[1]),
                      "cardiac_insufficiency_recurred": False, "pdf_page": 2},
        "baseline_values_unavailable_for_prediction": ["ejection_fraction", "serum_creatinine", "serum_sodium"],
        "cohort_training_or_prediction_used": False,
    }


def load_cohort(path):
    data = pd.read_csv(path, usecols=COHORT_COLUMNS)[COHORT_COLUMNS]
    if data.empty:
        raise ValueError("The cohort CSV contains no patient records.")
    duplicates = int(data.duplicated().sum())
    if duplicates:
        data = data.drop_duplicates()
    missing = data.isna().sum()
    numerical = data.apply(pd.to_numeric, errors="coerce")
    valid = numerical.apply(np.isfinite)
    valid[CONTINUOUS + ["time"]] &= numerical[CONTINUOUS + ["time"]].gt(0)
    valid["ejection_fraction"] &= numerical["ejection_fraction"].le(100)
    valid[BINARY + [TARGET]] &= numerical[BINARY + [TARGET]].isin([0, 1])
    invalid = (data.notna() & ~valid).sum()
    return numerical.where(valid), missing, invalid, duplicates


def describe(data, missing, invalid):
    summary = data.describe().T
    summary["missing_in_csv"] = missing
    summary["invalid_marked_missing"] = invalid
    fields = CONTINUOUS + ["time"]
    q1 = summary.loc[fields, "25%"]
    q3 = summary.loc[fields, "75%"]
    iqr = q3 - q1
    lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    summary["iqr_lower_fence"] = lower
    summary["iqr_upper_fence"] = upper
    flagged = data[fields].lt(lower) | data[fields].gt(upper)
    summary["iqr_outliers_retained"] = flagged.sum().astype("Int64")
    return summary


def test_factors(data):
    results = []
    for field in FEATURES:
        alive = data.loc[data[TARGET].eq(0), field].dropna()
        dead = data.loc[data[TARGET].eq(1), field].dropna()
        if min(len(alive), len(dead)) < 2 or pd.concat([alive, dead]).nunique() < 2:
            continue
        if field in BINARY:
            test = "Fisher exact"
            p_value = fisher_exact([[dead.sum(), len(dead) - dead.sum()],
                                    [alive.sum(), len(alive) - alive.sum()]]).pvalue
        else:
            test = "Welch t"
            p_value = ttest_ind(dead, alive, equal_var=False).pvalue
        results.append({
            "feature": field, "test": test, "n_no_recorded_death": len(alive),
            "n_death": len(dead), "mean_no_recorded_death": alive.mean(),
            "mean_death": dead.mean(), "mean_difference": dead.mean() - alive.mean(),
            "p_value": p_value,
        })
    ranking = pd.DataFrame(results)
    ranking["p_bh"] = false_discovery_control(ranking["p_value"].to_numpy(), method="bh")
    return ranking.sort_values(["p_bh", "p_value"])


def draw_heatmap(data, path):
    corr = data[FEATURES + [TARGET]].corr(method="pearson")
    fig, ax = plt.subplots(figsize=(11, 8.5), layout="constrained")
    img = ax.imshow(corr, vmin=-1, vmax=1, cmap="RdBu_r")
    labels = [label.replace("_", " ") if label != TARGET else TARGET for label in corr.columns]
    ticks = np.arange(len(labels))
    ax.set_xticks(ticks, labels, rotation=45, ha="right")
    ax.set_yticks(ticks, labels)
    for (row, col), value in np.ndenumerate(corr.to_numpy()):
        ax.text(col, row, f"{value:.2f}", ha="center", va="center", fontsize=8,
                color="white" if abs(value) > 0.55 else "black")
    ax.set_title("Pearson correlations among baseline features and death event")
    fig.colorbar(img, ax=ax, label="Pearson r", shrink=0.85)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def build_models():
    scaled = ColumnTransformer([
        ("continuous", make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True),
                                     StandardScaler()), OTHER_CONTINUOUS),
        ("log_continuous", make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True),
                                         FunctionTransformer(np.log1p), StandardScaler()), LOG_FIELDS),
        ("binary", SimpleImputer(strategy="most_frequent", keep_empty_features=True), BINARY),
    ])
    unscaled = ColumnTransformer([
        ("continuous", SimpleImputer(strategy="median", keep_empty_features=True), CONTINUOUS),
        ("binary", SimpleImputer(strategy="most_frequent", keep_empty_features=True), BINARY),
    ])
    return {
        "Logistic Regression": make_pipeline(scaled, LogisticRegression(max_iter=1000, random_state=SEED)),
        "Random Forest": make_pipeline(unscaled, RandomForestClassifier(
            n_estimators=300, min_samples_leaf=5, random_state=SEED)),
        "MLP": make_pipeline(clone(scaled), MLPClassifier(
            hidden_layer_sizes=(12, 6), activation="tanh", solver="lbfgs",
            alpha=5, max_iter=2000, random_state=SEED)),
    }


def compare_models(x_train, x_test, y_train, y_test, path):
    folds = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=SEED)
    results = []
    fitted: dict[str, Pipeline] = {}
    fig, ax = plt.subplots(figsize=(7, 6), layout="constrained")
    for name, pipeline in build_models().items():
        cv = cross_val_score(pipeline, x_train, y_train, cv=folds, scoring="roc_auc", error_score="raise")
        pipeline.fit(x_train, y_train)
        fitted[name] = pipeline
        score = pipeline.predict_proba(x_test)[:, 1]
        predicted = (score >= THRESHOLD).astype(int)
        results.append({
            "model": name, "train_cv_auc_mean": cv.mean(), "train_cv_auc_sd": cv.std(ddof=1),
            "test_accuracy": accuracy_score(y_test, predicted),
            "test_precision": precision_score(y_test, predicted, zero_division=0),
            "test_recall": recall_score(y_test, predicted, zero_division=0),
            "test_f1": f1_score(y_test, predicted, zero_division=0),
            "test_auc": roc_auc_score(y_test, score),
            "test_brier": brier_score_loss(y_test, score),
        })
        RocCurveDisplay.from_predictions(y_test, score, ax=ax, name=name)
    ax.plot([0, 1], [0, 1], "--", color="0.5", linewidth=1, label="Chance")
    ax.legend(loc="lower right")
    ax.set_title("ROC curves on the held-out test set")
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return pd.DataFrame(results).sort_values("train_cv_auc_mean", ascending=False, kind="stable"), fitted


def read_patient(path):
    values = EXAMPLE_PATIENT if path is None else json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(values, dict) or set(values) != set(FEATURES):
        raise ValueError(f"The patient JSON must contain these 11 fields: {', '.join(FEATURES)}")
    for field, value in values.items():
        if type(value) not in (int, float) or not np.isfinite(value):
            raise ValueError(f"{field} must be a finite numeric value.")
        if field in BINARY and value not in (0, 1):
            raise ValueError(f"{field} must use 0/1 coding.")
        if field in CONTINUOUS and (value <= 0 or (field == "ejection_fraction" and value > 100)):
            raise ValueError(f"{field} is outside its valid range.")
    return values


def write_json(path, values):
    path.write_text(json.dumps(values, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pdf", type=Path, default=HERE / PDF_NAME)
    parser.add_argument("--csv", type=Path, default=HERE.parent / "task1" / "heart_failure_clinical_records_dataset.csv")
    parser.add_argument("--output", type=Path, default=HERE / "results")
    parser.add_argument("--patient", type=Path, help="JSON file with 11 baseline values. Defaults to a fictional example.")
    args = parser.parse_args()
    patient = read_patient(args.patient)
    case = read_case_report(args.pdf)
    cohort, missing, invalid, duplicates = load_cohort(args.csv)
    labeled = cohort.dropna(subset=[TARGET])
    x_train, x_test, y_train, y_test = train_test_split(
        labeled[FEATURES], labeled[TARGET].astype(int), test_size=TEST_FRACTION,
        random_state=SEED, stratify=labeled[TARGET],
    )
    args.output.mkdir(parents=True, exist_ok=True)
    write_json(args.output / "pdf_case.json", case)
    describe(cohort, missing, invalid).to_csv(args.output / "descriptive_statistics.csv", index_label="field")
    ranking = test_factors(labeled)
    ranking.to_csv(args.output / "factor_tests.csv", index=False)
    draw_heatmap(cohort, args.output / "correlation_heatmap.png")
    metrics, fitted = compare_models(x_train, x_test, y_train, y_test, args.output / "roc_curves.png")
    metrics.to_csv(args.output / "model_metrics.csv", index=False)

    mlp = fitted["MLP"][-1]
    write_json(args.output / "cohort_summary.json", {
        "records_after_deduplication": len(cohort),
        "observations_with_outcome": len(labeled),
        "recorded_deaths": int(labeled[TARGET].sum()),
        "without_recorded_death": int(labeled[TARGET].eq(0).sum()),
        "exact_duplicate_rows_removed": duplicates,
        "missing_values": int(missing.sum()),
        "invalid_values_marked_missing": int(invalid.sum()),
        "rows_without_valid_outcome": len(cohort) - len(labeled),
        "baseline_feature_count": len(FEATURES),
        "train": {"records": len(y_train), "deaths": int(y_train.sum())},
        "test": {"records": len(y_test), "deaths": int(y_test.sum())},
        "random_seed": SEED,
        "test_fraction": TEST_FRACTION,
        "training_cv_folds": CV_FOLDS,
        "classification_threshold": THRESHOLD,
        "mlp_hidden_layers": list(mlp.hidden_layer_sizes),
        "mlp_trainable_parameters": sum(int(array.size) for array in mlp.coefs_ + mlp.intercepts_),
        "mlp_alpha": mlp.alpha,
        "random_forest_trees": fitted["Random Forest"][-1].n_estimators,
        "random_forest_min_samples_leaf": fitted["Random Forest"][-1].min_samples_leaf,
    })

    selected = metrics.iloc[0]["model"]
    new_patient = pd.DataFrame([patient], columns=FEATURES)
    probabilities = {name: float(model.predict_proba(new_patient)[0, 1]) for name, model in fitted.items()}
    write_json(args.output / "patient_prediction.json", {
        "input_type": "fictional_example" if args.patient is None else "user_supplied",
        "baseline_features": patient,
        "selected_by_training_cv_auc": selected,
        "selected_death_event_probability": probabilities[selected],
        "probabilities_by_model": probabilities,
        "endpoint": "Death recorded during observed follow-up, with no fixed time horizon.",
    })

    print(f"Read {case['pdf_pages']} PDF pages. The report describes {case['reported_patients']} patient.")
    print(f"Cohort: {len(cohort)} rows, {int(labeled[TARGET].sum())} deaths, {duplicates} exact duplicates removed.")
    print(f"Missing CSV values: {missing.sum()}. Invalid values marked missing: {invalid.sum()}.")
    print(f"Rows excluded for missing/invalid outcomes: {len(cohort) - len(labeled)}.")
    print(f"Training: {len(y_train)} ({y_train.sum()} deaths). Test: {len(y_test)} ({y_test.sum()} deaths).")
    print("\nTop three baseline factors by adjusted p-value")
    print(ranking[["feature", "mean_no_recorded_death", "mean_death", "p_bh"]].head(3).to_string(index=False))
    print("\nModel evaluation at classification threshold 0.50")
    print(metrics.to_string(index=False, float_format=lambda value: f"{value:.4f}"))
    print(f"New-patient death-event probability ({selected}): {probabilities[selected]:.2%}")


if __name__ == "__main__":
    main()
