## plot metrics
import csv
import argparse
import math
import matplotlib.pyplot as plt

def moving_average(seq, k):
    if k <= 1:
        return seq
    out = []
    window_sum = 0.0
    q = []
    for i, v in enumerate(seq):
        q.append(v)
        window_sum += v
        if len(q) > k:
            window_sum -= q.pop(0)
        out.append(window_sum / len(q))
    return out

def read_metrics(csv_path):
    epochs, train_loss, val_loss, val_iou = [], [], [], []
    with open(csv_path, 'r', newline='') as f:
        reader = csv.DictReader(f)
        for row in reader:
            try:
                epochs.append(int(row['epoch']))
                train_loss.append(float(row['train_loss']))
                val_loss.append(float(row['val_loss']))
                val_iou.append(float(row.get('val_iou', 0.0)))
            except (ValueError, KeyError):
                continue
    if not epochs:
        raise RuntimeError("No valid rows parsed from CSV.")
    return epochs, train_loss, val_loss, val_iou

def main():
    ap = argparse.ArgumentParser(description="Plot training/validation loss and IoU.")
    ap.add_argument("--csv", required=True, help="Path to metrics CSV (e.g., loss_stat_smp_unet.csv).")
    ap.add_argument("--smooth", type=int, default=1, help="Moving average window (epochs). Use 1 for no smoothing.")
    ap.add_argument("--title", default="Training Curve")
    ap.add_argument("--save", default=None, help="Optional path to save figure (e.g., metrics.png).")
    ap.add_argument("--show", action="store_true", help="Show interactive window.")
    args = ap.parse_args()

    epochs, train_loss, val_loss, val_iou = read_metrics(args.csv)

    if args.smooth > 1:
        train_loss_s = moving_average(train_loss, args.smooth)
        val_loss_s   = moving_average(val_loss, args.smooth)
        val_iou_s    = moving_average(val_iou, args.smooth)
    else:
        train_loss_s, val_loss_s, val_iou_s = train_loss, val_loss, val_iou

    fig, ax1 = plt.subplots(figsize=(9, 5))
    ax2 = ax1.twinx()

    l1, = ax1.plot(epochs, train_loss_s, color="#1f77b4", lw=2, label="Train Loss")
    l2, = ax1.plot(epochs, val_loss_s, color="#ef803f", lw=2, alpha=0.9, label="Val Loss")
    l3, = ax2.plot(epochs, val_iou_s, color="#2ca02c", lw=3, alpha=0.7, label="Val IoU")

    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax2.set_ylabel("IoU")
    ax1.set_title(args.title)
    

    # Align y-axis zeros if ranges are similar (optional)
    # ax1.set_ylim(bottom=0)
    ax1.set_ylim([0.0, 1.30])
    ax2.set_ylim([0.25, 1.05])
    # ax2.set_ylim(bottom=0)

    # Build combined legend
    lines = [l1, l2, l3]
    labels = [ln.get_label() for ln in lines]
    ax1.legend(lines, labels, loc="best")

    ax1.grid(alpha=0.25)

    if args.save:
        fig.tight_layout()
        fig.savefig(args.save, dpi=150)
        print(f"Saved plot to {args.save}")

    if args.show or not args.save:
        plt.show()

if __name__ == "__main__":
    main()