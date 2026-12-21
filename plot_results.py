import json

import matplotlib.pyplot as plt
import pandas as pd


def plot_result(ax, filename, imagenet_acc, metric, ylabel):
    with open(filename, "r") as f:
        results = json.load(f)

    x = []
    y = []

    for model_name, result in results.items():
        if result == "Failed" or model_name not in imagenet_acc:
            continue

        x.append(imagenet_acc[model_name])
        y.append(result if metric is None else result[metric])

    ax.scatter(x, y, s=15, alpha=0.6)
    ax.set_xlabel("ImageNet Top-1 Accuracy (%)")
    ax.set_ylabel(ylabel)


def main():
    df = pd.read_csv("assets/results-imagenet.csv")
    imagenet_acc = df.groupby("model")["top1"].max()

    old_df = pd.read_csv("assets/results-imagenet_old.csv")
    old_acc = old_df.groupby("model")["top1"].max()
    imagenet_acc = imagenet_acc.combine_first(old_acc)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4), sharex=True)

    plot_result(
        axes[0], "outs/closure.json", imagenet_acc,
        None, "Closure Score"
    )

    plot_result(
        axes[1], "outs/illusion_probe.json", imagenet_acc,
        "val", "Illusion Probe Val Accuracy (%)"
    )

    plot_result(
        axes[2], "outs/shape_probe.json", imagenet_acc,
        "test", "Shape Probe Test Accuracy (%)"
    )

    axes[0].axhline(0, color="gray", linestyle="--", linewidth=1)

    plt.tight_layout()
    plt.savefig("outs/results_vs_imagenet.png", dpi=300)
    plt.show()


if __name__ == "__main__":
    main()
