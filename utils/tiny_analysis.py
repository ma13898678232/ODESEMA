import csv
import json
import os

import numpy as np


def is_tiny_analysis_enabled(args):
    return args.get("tiny_analysis", False) and args.get("dataset", "").lower() == "tinytimagenet"


def init_tiny_analysis(args):
    if not is_tiny_analysis_enabled(args):
        return None

    output_dir = args.get(
        "tiny_analysis_dir",
        os.path.join("logs", "tiny_analysis", args["model_name"], args["prefix"]),
    )
    os.makedirs(output_dir, exist_ok=True)
    return {
        "output_dir": output_dir,
        "task_accuracy": [],
        "expanded_adapters": [],
        "rd_scores": [],
        "forgetting": [],
        "accuracy_matrix": [],
    }


def count_expanded_adapters(network):
    network = network.module if hasattr(network, "module") else network
    expanded_adapters = 0
    expandable_modules = 0

    for module in network.modules():
        if hasattr(module, "adapters") and hasattr(module, "num_adapters"):
            expandable_modules += 1
            expanded_adapters += max(0, int(module.num_adapters) - 1)

    return 0 if expandable_modules == 0 else expanded_adapters


def update_tiny_analysis(analysis, task_id, acc_matrix, top1_acc, network, rd_summary):
    if analysis is None:
        return

    analysis["task_accuracy"].append(
        {
            "task": task_id,
            "top1": _to_float(top1_acc),
        }
    )
    analysis["expanded_adapters"].append(
        {
            "task": task_id,
            "expanded_adapters": count_expanded_adapters(network),
        }
    )
    analysis["rd_scores"].append(
        {
            "task": task_id,
            "rd_mean": _to_float(rd_summary.get("mean")),
            "rd_std": _to_float(rd_summary.get("std")),
            "rd_max": _to_float(rd_summary.get("max")),
            "rd_count": int(rd_summary.get("count", 0)),
        }
    )

    matrix = _matrix_from_rows(acc_matrix)
    analysis["accuracy_matrix"] = _nan_to_none(matrix.tolist())
    analysis["forgetting"] = _compute_task_forgetting(matrix)


def export_tiny_analysis(analysis):
    if analysis is None:
        return

    output_dir = analysis["output_dir"]
    _write_csv(
        os.path.join(output_dir, "task_accuracy_curve.csv"),
        ["task", "top1"],
        analysis["task_accuracy"],
    )
    _write_csv(
        os.path.join(output_dir, "expanded_adapters_per_task.csv"),
        ["task", "expanded_adapters"],
        analysis["expanded_adapters"],
    )
    _write_csv(
        os.path.join(output_dir, "rd_score_curve.csv"),
        ["task", "rd_mean", "rd_std", "rd_max", "rd_count"],
        analysis["rd_scores"],
    )
    _write_csv(
        os.path.join(output_dir, "forgetting_per_task.csv"),
        ["task", "forgetting"],
        analysis["forgetting"],
    )

    with open(os.path.join(output_dir, "tiny_analysis_summary.json"), "w") as f:
        json.dump(_nan_to_none(analysis), f, indent=2)


def _matrix_from_rows(rows):
    nb_tasks = len(rows)
    matrix = np.full((nb_tasks, nb_tasks), np.nan)
    for row_idx, row in enumerate(rows):
        row = np.asarray(row, dtype=float)
        matrix[row_idx, : len(row)] = row
    return matrix


def _compute_task_forgetting(matrix):
    if matrix.size == 0:
        return []

    nb_tasks = matrix.shape[0]
    if nb_tasks == 1:
        return [{"task": 0, "forgetting": 0.0}]

    final_row = matrix[nb_tasks - 1]
    forgetting = []
    for task_id in range(nb_tasks - 1):
        previous_best = np.nanmax(matrix[: nb_tasks - 1, task_id])
        value = previous_best - final_row[task_id]
        forgetting.append({"task": task_id, "forgetting": _to_float(np.around(value, 2))})
    forgetting.append({"task": nb_tasks - 1, "forgetting": 0.0})
    return forgetting


def _write_csv(path, fieldnames, rows):
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _to_float(value):
    if value is None:
        return None
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and np.isnan(value):
        return None
    return float(value)


def _nan_to_none(value):
    if isinstance(value, dict):
        return {k: _nan_to_none(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_nan_to_none(v) for v in value]
    if isinstance(value, np.ndarray):
        return _nan_to_none(value.tolist())
    if isinstance(value, np.generic):
        return _nan_to_none(value.item())
    if isinstance(value, float) and np.isnan(value):
        return None
    return value
