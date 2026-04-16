import torch
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from .metrics import compute_map, compute_precision_recall, compute_map_range
from .data import CLASSES


def evaluate_model(
    model, dataloader, device, img_size=640, num_classes=11, conf_thresh=0.05
):
    model.eval()
    all_preds = []
    all_gts = []

    with torch.no_grad():
        for imgs, targets in dataloader:
            imgs = imgs.to(device)
            raw_outputs = model(imgs)
            preds = model.decode_predictions(raw_outputs, conf_thresh=conf_thresh)
            all_preds.extend(preds)

            bs = imgs.shape[0]
            for b in range(bs):
                mask = targets[:, 0] == b
                gt = targets[mask]
                if gt.numel() > 0:
                    gt_cls = gt[:, 1].long().unsqueeze(1)
                    gt_bbox = gt[:, 2:6]
                    all_gts.append(torch.cat([gt_cls.float(), gt_bbox], dim=1).cpu())
                else:
                    all_gts.append(torch.zeros((0, 5)))

    map50, ap_per_class = compute_map(all_preds, all_gts, num_classes, 0.5)
    map_50_95 = compute_map_range(all_preds, all_gts, num_classes)
    precision, recall = compute_precision_recall(all_preds, all_gts, num_classes, 0.5)

    results = {
        "mAP@0.5": map50,
        "mAP@0.5:0.95": map_50_95,
        "Precision": precision,
        "Recall": recall,
    }

    for cls_id, ap in ap_per_class.items():
        cls_name = CLASSES[cls_id] if cls_id < len(CLASSES) else f"class_{cls_id}"
        results[f"AP_{cls_name}"] = ap

    return results


def compare_results(results_dict, metric_keys=None):
    if metric_keys is None:
        sample = list(results_dict.values())[0]
        metric_keys = [k for k in sample if not k.startswith("AP_")]

    rows = []
    for model_name, res in results_dict.items():
        row = {"Model": model_name}
        for k in metric_keys:
            row[k] = res.get(k, 0.0)
        rows.append(row)

    df = pd.DataFrame(rows)
    return df


def plot_comparison(df, metrics=None, title="Model Comparison"):
    if "Model" not in df.columns:
        df = df.reset_index().rename(columns={"index": "Model"})
    if metrics is None:
        metrics = [c for c in df.columns if c != "Model" and not c.startswith("AP_")]

    fig, axes = plt.subplots(1, len(metrics), figsize=(5 * len(metrics), 5))
    if len(metrics) == 1:
        axes = [axes]

    for ax, metric in zip(axes, metrics):
        sns.barplot(data=df, x="Model", y=metric, ax=ax, palette="viridis")
        ax.set_title(metric)
        ax.set_ylim(0, 1)
        for container in ax.containers:
            ax.bar_label(container, fmt="%.3f", fontsize=9)

    plt.suptitle(title, fontsize=14)
    plt.tight_layout()
    return fig


def plot_ap_per_class(ap_dict, title="AP per Class"):
    names = [
        CLASSES[k] if k < len(CLASSES) else f"class_{k}" for k in sorted(ap_dict.keys())
    ]
    values = [ap_dict[k] for k in sorted(ap_dict.keys())]

    fig, ax = plt.subplots(figsize=(12, 5))
    bars = ax.bar(names, values, color=sns.color_palette("viridis", len(names)))
    ax.set_ylim(0, 1)
    ax.set_ylabel("AP")
    ax.set_title(title)
    plt.xticks(rotation=45, ha="right")
    for bar, val in zip(bars, values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.02,
            f"{val:.3f}",
            ha="center",
            va="bottom",
            fontsize=8,
        )
    plt.tight_layout()
    return fig


def plot_training_curves(train_metrics, val_metrics, title="Training Curves"):
    epochs = range(1, len(train_metrics) + 1)
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))

    train_loss = [m["loss"] for m in train_metrics]
    val_loss = [m["val_loss"] for m in val_metrics]
    axes[0, 0].plot(epochs, train_loss, label="Train")
    axes[0, 0].plot(epochs, val_loss, label="Val")
    axes[0, 0].set_title("Total Loss")
    axes[0, 0].legend()

    map50 = [m["mAP50"] for m in val_metrics]
    axes[0, 1].plot(epochs, map50)
    axes[0, 1].set_title("mAP@0.5")

    map_50_95 = [m["mAP50-95"] for m in val_metrics]
    axes[1, 0].plot(epochs, map_50_95)
    axes[1, 0].set_title("mAP@0.5:0.95")

    prec = [m["precision"] for m in val_metrics]
    rec = [m["recall"] for m in val_metrics]
    axes[1, 1].plot(epochs, prec, label="Precision")
    axes[1, 1].plot(epochs, rec, label="Recall")
    axes[1, 1].set_title("Precision / Recall")
    axes[1, 1].legend()

    plt.suptitle(title)
    plt.tight_layout()
    return fig
