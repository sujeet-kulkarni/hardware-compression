from pathlib import Path
import csv


def visualize_run(run_dir: str | Path, output_dir: str | Path | None = None) -> list[Path]:
    """Plot recorded measurements when matplotlib is installed."""
    try:
        import matplotlib.pyplot as plt
    except ImportError as error:
        raise RuntimeError("Install the dev extra to generate plots") from error
    run_path = Path(run_dir)
    destination = Path(output_dir) if output_dir else run_path / "plots"
    destination.mkdir(parents=True, exist_ok=True)
    with (run_path / "benchmark.csv").open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    names = [row.get("stage", "unknown") for row in rows]
    paths = []
    for metric in ("parameters", "model_size_mb", "ram_mb", "accuracy", "latency_ms", "compression_percent", "speedup"):
        numeric_rows = [(name, float(row[metric])) for name, row in zip(names, rows) if row.get(metric) not in (None, "", "NOT_AVAILABLE")]
        if not numeric_rows:
            continue
        figure, axis = plt.subplots()
        axis.bar([name for name, _ in numeric_rows], [value for _, value in numeric_rows])
        axis.set_title(metric.replace("_", " ").title())
        axis.tick_params(axis="x", labelrotation=45)
        path = destination / f"{metric}.png"
        figure.savefig(path, bbox_inches="tight")
        plt.close(figure)
        paths.append(path)
    return paths