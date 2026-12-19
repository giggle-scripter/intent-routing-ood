"""Tổng hợp bảng và hình M5 từ kết quả M3 đã lưu."""

import csv
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

from src.ood_artifacts import read_json_object
from src.plot_ood import plot_confusion_matrix

_ARTIFACTS = Path(__file__).resolve().parents[1] / "artifacts"
_METHODS = {
    "closed": "Closed",
    "msp": "MSP",
    "entropy": "Entropy",
    "margin": "Margin",
    "temperature_scaled_msp": "TS-MSP",
}
_BASELINE_METHODS = ("closed", "msp", "entropy", "margin")
_DISTILBERT_METHODS = (*_BASELINE_METHODS, "temperature_scaled_msp")
_BASELINE_COLOR = "#37688e"
_DISTILBERT_COLOR = "#087f70"
_MARGIN_COLOR = "#b45309"


def comparison_rows(results_dir: Path) -> list[dict]:
    """Kiểm tra metrics validation/test với frozen config rồi ghép thành chín dòng M5.

    Dùng lại metrics đã lưu và lựa chọn detector từ validation.
    """
    rows = []
    test_dataset = None
    for model, classifier, prefix, methods, selected in (
        ("baseline", "TF-IDF + Logistic Regression", "B", _BASELINE_METHODS, "msp"),
        ("distilbert", "DistilBERT", "D", _DISTILBERT_METHODS, "entropy"),
    ):
        test = read_json_object(results_dir / f"{model}_ood_full_matrix_metrics.json")
        val = read_json_object(results_dir / f"{model}_ood_validation_metrics.json")
        frozen = read_json_object(results_dir / f"{model}_ood_config.json")
        for report in (test, val, frozen):
            if (
                report["model"] != model
                or report["best_validation_method"] != selected
                or set(report["detectors"]) != set(methods)
                or any(report[key] != frozen[key] for key in (
                    "dataset", "checkpoint_sha256", "class_ids", "oos_label_id"
                ))
            ):
                raise ValueError(f"Inconsistent M3 artifacts for {model}")
        if (
            test["split"] != "test"
            or val["split"] != "validation"
            or frozen["selection"]["split"] != "validation"
            or frozen["selection"]["reject_rule"] != ">="
        ):
            raise ValueError(f"Invalid split or selection rule for {model}")
        if test_dataset is not None and test_dataset != test["dataset"]:
            raise ValueError("The classifiers must use the same CLINC150 splits")
        test_dataset = test["dataset"]

        for method in methods:
            result, validation, config = (r["detectors"][method] for r in (test, val, frozen))
            ood, routing = result["ood"], result["routing"]
            threshold = config["threshold"]
            if result["threshold"] != threshold or validation["threshold"] != threshold:
                raise ValueError(f"Frozen threshold mismatch for {model}/{method}")
            if ood["tp"] + ood["fn"] != 1000 or ood["fp"] + ood["tn"] != 4500:
                raise ValueError(f"Unexpected CLINC150 plus test counts for {model}/{method}")
            if method == "closed" and any(
                ood[key] is not None for key in ("auroc", "aupr_out", "fpr95")
            ):
                raise ValueError(f"A closed reference has ranking metrics for {model}")
            calibration = config["calibration"]
            if method == "temperature_scaled_msp" and (
                calibration["temperature"] != val["calibration_fit"]["temperature"]
                or calibration["temperature"] != frozen["calibration_fit"]["temperature"]
            ):
                raise ValueError("Frozen temperature differs from the validation fit")
            rows.append({
                "experiment_id": f"E{len(rows)}",
                "configuration": f"{prefix}-{_METHODS[method]}",
                "classifier": classifier,
                "ood_method": config["scoring_method"] or "none",
                "calibration_method": calibration["method"],
                "threshold": threshold,
                "temperature": calibration["temperature"],
                "selected_on_validation": method == selected,
                "validation_ood_f1": validation["ood"]["ood_f1"],
                **ood,
                **routing,
            })
    return rows


def save_figures(rows: list[dict], figures_dir: Path) -> None:
    configs = {row["configuration"]: row for row in rows}
    fig, ax = plt.subplots(figsize=(8.5, 4.4), layout="constrained")
    order = ("B-Closed", "B-MSP", "D-Closed", "D-Entropy")
    bars = ax.barh(
        order, [configs[name]["end_to_end_routing_accuracy"] for name in order],
        color=("#aab5c0", _BASELINE_COLOR, "#aab5c0", _DISTILBERT_COLOR), height=0.58,
    )
    ax.bar_label(bars, labels=[f"{bar.get_width():.2%}" for bar in bars], padding=6)
    ax.invert_yaxis()
    ax.set(xlim=(0, 1), xlabel="Routing accuracy", title="Effect of OOD rejection on routing")
    ax.xaxis.set_major_formatter(PercentFormatter(xmax=1))
    ax.grid(axis="x", alpha=0.22)
    ax.set_axisbelow(True)
    fig.savefig(figures_dir / "final_routing_comparison.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8.5, 5.3), layout="constrained")
    # Đặt nhãn lệch nhau để các điểm DistilBERT ở gần nhau vẫn đọc được.
    offsets = {
        "B-MSP": (9, -2), "B-Entropy": (10, -3), "B-Margin": (10, -3),
        "D-MSP": (10, -14), "D-Entropy": (-7, 13), "D-Margin": (12, -1),
        "D-TS-MSP": (11, 8),
    }
    for name, (dx, dy) in offsets.items():
        row = configs[name]
        x, y = row["known_rejection_rate"], row["ood_recall"]
        color = _BASELINE_COLOR if name.startswith("B-") else _DISTILBERT_COLOR
        if name == "D-Margin":
            color = _MARGIN_COLOR
        highlight = name in {"D-Entropy", "D-Margin"}
        ax.scatter(x, y, color=color, s=90 if highlight else 52, marker="D" if highlight else "o")
        ax.annotate(
            name, (x, y), xytext=(dx, dy), textcoords="offset points",
            ha="right" if dx < 0 else "left", va="center", color=color,
            fontweight="bold" if highlight else "normal",
        )
    ax.set(
        xlabel="Known queries rejected", ylabel="OOD recall",
        title="OOD trade-off at frozen thresholds",
    )
    ax.xaxis.set_major_formatter(PercentFormatter(xmax=1))
    ax.yaxis.set_major_formatter(PercentFormatter(xmax=1))
    ax.margins(x=0.24, y=0.15)
    ax.grid(alpha=0.22)
    ax.set_axisbelow(True)
    fig.savefig(figures_dir / "final_ood_tradeoff.png", dpi=180)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(9, 4.7), layout="constrained")
    fig.suptitle("Binary OOD confusion matrices on test")
    for ax, name in zip(axes, ("B-MSP", "D-Entropy"), strict=True):
        plot_confusion_matrix(configs[name], title=name, ax=ax)
        image = ax.images[0]
        image.colorbar.remove()
        image.set_clim(0, 4500)
        ax.set(xlabel="Predicted group", ylabel="True group")
    fig.colorbar(axes[0].images[0], ax=axes, label="Test samples", shrink=0.8)
    fig.savefig(figures_dir / "final_ood_confusion_matrix.png", dpi=180)
    plt.close(fig)


def main() -> None:
    results_dir = _ARTIFACTS / "results"
    rows = comparison_rows(results_dir)
    with (results_dir / "final_comparison.csv").open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    save_figures(rows, _ARTIFACTS / "figures")


if __name__ == "__main__":
    main()
