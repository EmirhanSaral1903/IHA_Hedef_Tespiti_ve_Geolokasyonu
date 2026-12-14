"""Stacked per-stage latency bars from benchmark_e2e.py JSON files.

    python scripts/plot_benchmark.py outputs/benchmark/latency_*.json
"""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

STAGES = [("preprocess", "Ön işleme"), ("inference_wall", "Çıkarım (+H2D/D2H)"),
          ("postprocess", "NMS / son işleme"), ("geolocation", "Geolokasyon + kovaryans")]


def main(paths):
    runs = [json.loads(Path(p).read_text()) for p in paths]
    fig, ax = plt.subplots(figsize=(8, 0.8 + 0.7 * len(runs)))
    labels = []
    for i, r in enumerate(runs):
        left = 0.0
        for j, (k, name) in enumerate(STAGES):
            v = r["stages_ms"][k]["mean"]
            ax.barh(i, v, left=left, color=f"C{j}", label=name if i == 0 else None)
            left += v
        e2e = r["stages_ms"].get("end_to_end", r["stages_ms"]["pipeline"])
        ax.plot(e2e["p95"], i, "k|", ms=18, mew=2, label="uçtan uca p95" if i == 0 else None)
        labels.append(f"{Path(r['backend']).stem}\n({r['backend_kind']})")
    ax.set_yticks(range(len(runs)), labels)
    ax.set_xlabel("ms / kare")
    ax.legend(loc="lower right", fontsize=8)
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    out = Path(paths[0]).parent / "latency_breakdown.png"
    fig.savefig(out, dpi=150)
    print("wrote", out)


if __name__ == "__main__":
    main(sys.argv[1:])
