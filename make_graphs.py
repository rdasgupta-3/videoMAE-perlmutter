import matplotlib.pyplot as plt

charts = [
    (
        "pretraining_accuracy",
        "Longer pretraining improved action recognition",
        ["950 epochs", "2,150 epochs"],
        [87.42, 88.45],
        "Top-1 accuracy (%)",
        "UCF-101 split 1  •  Both checkpoints fine-tuned for 100 epochs",
    ),
    (
        "gpu_scaling",
        "Eight GPUs processed 1.71× as many clips per second",
        ["4 GPUs", "8 GPUs"],
        [335.3, 574.9],
        "Throughput (clips/s)",
        "Perlmutter A100 benchmark  •  24 clips per GPU per step",
    ),
]

for filename, title, labels, values, axis_label, subtitle in charts:
    fig, ax = plt.subplots(figsize=(10, 4.8))
    fig.subplots_adjust(left=0.19, right=0.91, top=0.72, bottom=0.18)
    fig.text(0.06, 0.90, title, fontsize=21, weight="bold")
    fig.text(0.06, 0.82, subtitle, fontsize=13)

    is_accuracy = filename == "pretraining_accuracy"

    for row, value in enumerate(values):
        if is_accuracy:
            ax.scatter(value, row, s=140, color="#ae173b")
            label = f"{value:g}%"
        else:
            color = ["#56687b", "#ae173b"][row]
            ax.barh(row, value, height=0.37, color=color)
            label = f"{value:g}"

        ax.annotate(
            label,
            xy=(value, row),
            xytext=(10, 0),
            textcoords="offset points",
            va="center",
            fontsize=15,
            weight="bold",
        )

    ax.set(
        yticks=[0, 1],
        yticklabels=labels,
        ylim=(1.6, -0.6),
        xlabel=axis_label,
        xlim=(85, 91) if is_accuracy else (0, 700),
    )
    ax.grid(axis="x", alpha=0.18)
    ax.set_axisbelow(True)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(labelsize=13)

    fig.savefig(f"{filename}.png", dpi=180)
    plt.close(fig)
