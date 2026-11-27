"""Render LaTeX values and table rows directly from the Task 2 analysis outputs."""

import csv
import json
from math import isclose
from pathlib import Path


HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
MODELS = {"Logistic Regression": "逻辑回归", "Random Forest": "随机森林", "MLP": "MLP"}
FACTORS = {
    "ejection_fraction": ("射血分数", r"\%", 2),
    "age": ("年龄", "岁", 2),
    "serum_creatinine": ("血清肌酐", "mg/dL", 3),
    "serum_sodium": ("血钠", "mEq/L", 2),
    "creatinine_phosphokinase": ("肌酸磷酸激酶", r"\(\mu\mathrm{g/L}\)", 1),
    "platelets": ("血小板计数", "原始尺度", 0),
    "time": ("观察时长", "天", 0),
    "anaemia": ("贫血", "比例", 3),
    "diabetes": ("糖尿病", "比例", 3),
    "high_blood_pressure": ("高血压", "比例", 3),
    "sex": ("性别（男性）", "比例", 3),
    "smoking": ("吸烟", "比例", 3),
}
METRICS = (
    ("train_cv_auc_mean", "训练集 CV AUC"),
    ("test_accuracy", "Accuracy"),
    ("test_precision", "Precision"),
    ("test_recall", "Recall"),
    ("test_f1", r"\(F_1\)"),
    ("test_auc", "ROC AUC"),
    ("test_brier", "Brier"),
)


def read_csv(name):
    with (RESULTS / name).open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def read_json(name):
    return json.loads((RESULTS / name).read_text(encoding="utf-8"))


def percent(value, digits=2):
    return f"{100 * value:.{digits}f}" + r"\%"


def p_value(value):
    mantissa, exponent = f"{float(value):.2e}".split("e")
    return rf"\({mantissa}\times 10^{{{int(exponent)}}}\)"


def tex_rows(rows):
    return "\n".join(" & ".join(map(str, row)) + r" \\" for row in rows)


def main():
    cohort = read_json("cohort_summary.json")
    case = read_json("pdf_case.json")
    example = read_json("patient_prediction.json")
    statistics = {row["field"]: row for row in read_csv("descriptive_statistics.csv")}
    factors = read_csv("factor_tests.csv")
    metrics = {row["model"]: row for row in read_csv("model_metrics.csv")}
    probabilities = example["probabilities_by_model"]
    cv_rank = sorted(MODELS, key=lambda name: float(metrics[name]["train_cv_auc_mean"]), reverse=True)
    selected = example["selected_by_training_cv_auc"]
    if (example["input_type"] != "fictional_example" or selected != cv_rank[0]
            or not isclose(example["selected_death_event_probability"], probabilities[selected])):
        raise ValueError("Run the Task 2 analysis with its default fictional example before building the paper.")
    for figure in ("correlation_heatmap.png", "roc_curves.png"):
        if not (RESULTS / figure).is_file():
            raise FileNotFoundError(RESULTS / figure)

    best_auc = max(MODELS, key=lambda name: float(metrics[name]["test_auc"]))
    best_recall = max(MODELS, key=lambda name: float(metrics[name]["test_recall"]))
    best_brier = min(MODELS, key=lambda name: float(metrics[name]["test_brier"]))
    follow_up, patient = statistics["time"], example["baseline_features"]
    macros = {
        "CohortN": cohort["records_after_deduplication"],
        "LabeledN": cohort["observations_with_outcome"],
        "DeathsN": cohort["recorded_deaths"],
        "NoDeathsN": cohort["without_recorded_death"],
        "DeathShare": percent(cohort["recorded_deaths"] / cohort["observations_with_outcome"], 1),
        "MissingN": cohort["missing_values"],
        "InvalidN": cohort["invalid_values_marked_missing"],
        "DuplicateN": cohort["exact_duplicate_rows_removed"],
        "MissingOutcomeN": cohort["rows_without_valid_outcome"],
        "FeatureN": cohort["baseline_feature_count"],
        "TrainN": cohort["train"]["records"],
        "TrainDeaths": cohort["train"]["deaths"],
        "TestN": cohort["test"]["records"],
        "TestDeaths": cohort["test"]["deaths"],
        "SplitSeed": cohort["random_seed"],
        "TestShare": percent(cohort["test_fraction"], 0),
        "CVFolds": cohort["training_cv_folds"],
        "DecisionThreshold": f"{cohort['classification_threshold']:.2f}",
        "HiddenLayers": "、".join(map(str, cohort["mlp_hidden_layers"])),
        "MLPParameters": cohort["mlp_trainable_parameters"],
        "MLPAlpha": cohort["mlp_alpha"],
        "ForestTrees": cohort["random_forest_trees"],
        "ForestLeaf": cohort["random_forest_min_samples_leaf"],
        "FollowMin": int(float(follow_up["min"])),
        "FollowMax": int(float(follow_up["max"])),
        "FollowMedian": int(float(follow_up["50%"])),
        "PDFPages": case["pdf_pages"],
        "CaseCount": case["reported_patients"],
        "CaseAge": case["demographics"]["age_years"],
        "CaseSex": case["demographics"]["sex"],
        "CaseHb": case["anaemia"]["initial_haemoglobin_g_L"],
        "CaseBNP": "、".join(map(str, case["bnp_ng_L"]["values_in_report_order"])),
        "CaseFollowYears": case["follow_up"]["reported_years_exceeded"],
        "TopFactorNames": "、".join(FACTORS[row["feature"]][0] for row in factors[:3]),
        "BestAUCModel": MODELS[best_auc],
        "BestAUC": f"{float(metrics[best_auc]['test_auc']):.4f}",
        "BestRecallModel": MODELS[best_recall],
        "BestRecall": f"{float(metrics[best_recall]['test_recall']):.4f}",
        "BestBrierModel": MODELS[best_brier],
        "BestBrier": f"{float(metrics[best_brier]['test_brier']):.4f}",
        "SelectedModel": MODELS[selected],
        "SelectedCV": f"{float(metrics[selected]['train_cv_auc_mean']):.4f}",
        "SelectedCVSD": f"{float(metrics[selected]['train_cv_auc_sd']):.4f}",
        "CVRunnerUp": MODELS[cv_rank[1]],
        "CVRunnerUpMean": f"{float(metrics[cv_rank[1]]['train_cv_auc_mean']):.4f}",
        "PatientAge": f"{patient['age']:g}",
        "PatientSex": {0: "女性", 1: "男性"}[patient["sex"]],
        "PatientEF": percent(patient["ejection_fraction"] / 100, 0),
        "PatientCreatinine": f"{patient['serum_creatinine']:g}",
        "SelectedRisk": percent(probabilities[selected]),
        "LRRisk": percent(probabilities["Logistic Regression"]),
        "ForestRisk": percent(probabilities["Random Forest"]),
        "MLPRisk": percent(probabilities["MLP"]),
    }
    descriptive_rows = []
    for field in ("age", "ejection_fraction", "serum_creatinine", "serum_sodium",
                  "creatinine_phosphokinase", "platelets", "time"):
        label, unit, _ = FACTORS[field]
        row = statistics[field]
        quartiles = [f"{float(row[quantile]):g}" for quantile in ("50%", "25%", "75%")]
        descriptive_rows.append((f"{label}（{unit}）",
                                 f"{quartiles[0]}（{quartiles[1]}--{quartiles[2]}）",
                                 row["iqr_outliers_retained"]))
    factor_rows = []
    for row in factors[:3]:
        label, unit, digits = FACTORS[row["feature"]]
        factor_rows.append((
            f"{label}（{unit}）",
            f"{float(row['mean_no_recorded_death']):.{digits}f}",
            f"{float(row['mean_death']):.{digits}f}",
            p_value(row["p_bh"]),
        ))
    model_rows = [
        (label, *(f"{float(metrics[name][key]):.4f}" for name in MODELS))
        for key, label in METRICS
    ]
    parts = ["% Generated by generate_paper_data.py from task2/results. Do not edit.\n"]
    parts.extend(rf"\newcommand{{\{key}}}{{{value}}}" + "\n" for key, value in macros.items())
    for name, rows in (("DescriptiveRows", descriptive_rows), ("FactorRows", factor_rows),
                       ("ModelRows", model_rows)):
        parts.append(rf"\newcommand{{\{name}}}{{%" + "\n" + tex_rows(rows) + "\n}\n")
    (HERE / "results_generated.tex").write_text("".join(parts), encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
