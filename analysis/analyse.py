"""Turn Inspect's .eval logs into the results table and plot.

  python analysis/analyse.py results/logs

Reports mean and standard deviation across seeds. A single run is never reported
on its own, and the robustness gap (clean minus perturbed) is computed per model.
"""
from __future__ import annotations
import sys
from pathlib import Path
import pandas as pd
from inspect_ai.log import list_eval_logs, read_eval_log


def rows(log_dir: str):
    for info in list_eval_logs(log_dir):
        log = read_eval_log(info.name, header_only=True)
        if log.status != "success" or not log.results:
            continue
        model = log.eval.model.split("/")[-1]
        seed = "".join(c for c in model if c.isdigit()) or "-"
        kind = ("control" if "control" in model else
                "finetuned" if "finetuned" in model else "base")
        for s in log.results.scores:
            # inspect's built-in exact() reports "mean"; our own scorers report
            # "accuracy". Looking for only one of them silently drops the other.
            acc = s.metrics.get("accuracy") or s.metrics.get("mean")
            if acc is None:
                continue
            yield {"task": log.eval.task.split("@")[-1], "model": model,
                   "kind": kind, "seed": seed, "scorer": s.name,
                   "accuracy": round(acc.value, 4), "n": log.results.total_samples}


def main(log_dir: str = "results/logs") -> None:
    df = pd.DataFrame(rows(log_dir))
    if df.empty:
        print(f"No successful eval logs in {log_dir}"); return
    df.to_csv("results/raw_scores.csv", index=False)

    summary = (df.groupby(["kind", "task", "scorer"])["accuracy"]
                 .agg(["mean", "std", "count"]).round(4).reset_index())
    print("\n== accuracy by condition (mean +/- sd over seeds) ==")
    print(summary.to_string(index=False))

    exact_ = summary[summary.scorer == "exact"]
    clean = exact_[exact_.task == "clean"].set_index("kind")["mean"]
    print("\n== robustness gap: clean minus perturbed (exact match) ==")
    for kind in exact_.kind.unique():
        if kind not in clean:
            continue
        for _, r in exact_[(exact_.kind == kind) & (exact_.task != "clean")].iterrows():
            print(f"  {kind:10} {r.task:14} {clean[kind] - r['mean']:+.3f}")

    wide = summary.pivot_table(index=["kind", "task"], columns="scorer", values="mean")
    if {"exact", "lenient_match"} <= set(wide.columns):
        wide["formatting_artefact"] = (wide["lenient_match"] - wide["exact"]).round(4)
        print("\n== scoring: lenient minus strict (how much is formatting) ==")
        print(wide.to_string())
    if "model_graded_qa" in wide.columns and "lenient_match" in wide.columns:
        wide["judge_minus_lenient"] = (wide["model_graded_qa"] - wide["lenient_match"]).round(4)
        print("\n== optional judge vs lenient match ==")
        print(wide[["lenient_match", "model_graded_qa", "judge_minus_lenient"]].to_string())
    summary.to_csv("results/summary.csv", index=False)
    print("\nwrote results/raw_scores.csv and results/summary.csv")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "results/logs")
