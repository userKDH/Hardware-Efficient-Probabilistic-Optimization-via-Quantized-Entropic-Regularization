"""Make a simple paper-preparation figure from the final CSV (matplotlib required)."""
from __future__ import annotations
import argparse
import csv
from pathlib import Path


def main():
    ap = argparse.ArgumentParser(description="Plot final gap distributions from final_runs.csv (not time trajectories)")

    # Optional positional CSV input.
    ap.add_argument("csv", nargs="?", default=str(Path(__file__).resolve().parent / "TSPLIB/benchmark_results/bays29/budget_1000000/final_runs.csv"),
                    help="Path to final_runs.csv")

    # Output can be a directory or an image filename.
    ap.add_argument("--out",
                    default=None,
                    help="Output image path or directory")

    a = ap.parse_args()

    # Import matplotlib only when plotting.
    import matplotlib.pyplot as plt

    p = Path(a.csv)
    if not p.exists():
        raise FileNotFoundError(f"CSV file not found: {p}")

    with p.open("r", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))

    data = {}
    for row in rows:
        if not row.get("best_gap_pct"):
            continue
        try:
            val = float(row["best_gap_pct"])
            data.setdefault(row["algorithm"], []).append(val)
        except ValueError:
            continue

    if not data:
        raise RuntimeError("No valid best_gap_pct values in the CSV")

    names = [name for name in data if len(data[name]) > 1]
    if not names:
        raise RuntimeError("At least one algorithm needs multiple runs for a boxplot")

    fig, ax = plt.subplots(figsize=(7.5, 4.8))

    # Use the compatible labels argument.
    ax.boxplot([data[k] for k in names], labels=names, showfliers=True)

    ax.set_ylabel("Best-so-far gap (%)")
    ax.set_xlabel("Algorithm")
    ax.set_title("CPU time-reference TSP benchmark (final runs)")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()

    # Resolve the output directory or explicit image filename.
    out_path = Path(a.out) if a.out else Path(__file__).resolve().parent / "reproduced_boxplots"
    if out_path.is_dir() or not out_path.suffix:
        out_path.mkdir(parents=True, exist_ok=True)
        save = out_path / "final_gap_boxplot.png"
    else:
        save = out_path
        save.parent.mkdir(parents=True, exist_ok=True)

    fig.savefig(save, dpi=220)
    plt.close(fig)
    print(f"Saved figure to: {save}")


if __name__ == "__main__":
    main()