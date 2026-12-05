import argparse
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from tdpy.verbosity import print

if __package__:
    from .classifier_metrics import confusion_counts_numpy as _confusion_counts_numpy, precision_recall_f1
    from .classifier_metrics import safe_div_zero as safe_div
else:
    from classifier_metrics import confusion_counts_numpy as _confusion_counts_numpy, precision_recall_f1
    from classifier_metrics import safe_div_zero as safe_div

def load_snr(path, col):
    print(f"Reading from {path}...")
    df = pd.read_csv(path)
    if col not in df.columns:
        raise ValueError(f"{col} not found in {path}, available: {df.columns}")
    return pd.to_numeric(df[col], errors="coerce").dropna().to_numpy()


def _save_figure(path):
    print(f"Writing to {path}...")
    plt.savefig(path)


def confusion(y_true, y_pred):
    tp, tn, fp, fn = _confusion_counts_numpy(y_true, y_pred)
    return tp, fp, tn, fn

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pos", help="CSV with positive cases", default="data_outputs/injected_transits_output6.csv")
    ap.add_argument("--neg", help="CSV with negative cases", default="data_outputs/noninjected_transits_output6.csv")
    ap.add_argument("--snr-col", default="snr")
    ap.add_argument("--outdir", default="data_outputs/run6analysis")
    ap.add_argument("--n-thresholds", type=int, default=200)
    args = ap.parse_args()

    os.makedirs(args.outdir, exist_ok=True)

    snr_pos = load_snr(args.pos, args.snr_col)
    snr_neg = load_snr(args.neg, args.snr_col)

    y_true = np.concatenate([np.ones(len(snr_pos)), np.zeros(len(snr_neg))])
    snr_all = np.concatenate([snr_pos, snr_neg])

    thresholds = np.logspace(np.log10(1), np.log10(100), args.n_thresholds)
    records = []
    for thr in thresholds:
        y_pred = (snr_all >= thr).astype(int)
        tp, fp, tn, fn = confusion(y_true, y_pred)
        prec, rec, f1 = precision_recall_f1(tp, fp, fn)
        records.append({"threshold":thr,"TP":tp,"FP":fp,"TN":tn,"FN":fn,
                        "precision":prec,"recall":rec,"f1":f1})

    df = pd.DataFrame(records)
    metrics_path = os.path.join(args.outdir, "metrics_by_threshold.csv")
    print(f"Writing to {metrics_path}...")
    df.to_csv(metrics_path, index=False)

    # f1 curve
    plt.figure()
    plt.plot(df["threshold"], df["f1"])
    plt.xlabel("Threshold"); plt.ylabel("F1 Score"); plt.title("F1 Curve")
    plt.xscale("log"); plt.ylim(0, 1.05)
    max_f1 = df["f1"].max()
    max_f1_threshold = df.loc[df["f1"].idxmax(), "threshold"]
    plt.axvline(x=max_f1_threshold, color='r', linestyle='--', label=f'Max F1 = {max_f1:.2f} at Threshold = {max_f1_threshold:.2f}')
    plt.legend()
    _save_figure(os.path.join(args.outdir, "f1_curve.png")); plt.close()

    # precision curve
    plt.figure()
    plt.plot(df["threshold"], df["precision"])
    plt.xlabel("Threshold"); plt.ylabel("Precision"); plt.title("Precision Curve")
    plt.xscale("log"); plt.ylim(0,1.05)
    plt.axvline(x=max_f1_threshold, color='r', linestyle='--', label=f'Max F1 = {max_f1:.2f} at Threshold = {max_f1_threshold:.2f}')
    plt.legend()
    _save_figure(os.path.join(args.outdir,"precision_curve.png")); plt.close()

    # recall curve
    plt.figure()
    plt.plot(df["threshold"], df["recall"])
    plt.xlabel("Threshold"); plt.ylabel("Recall"); plt.title("Recall Curve")
    plt.xscale("log"); plt.ylim(0,1.05)
    plt.axvline(x=max_f1_threshold, color='r', linestyle='--', label=f'Max F1 = {max_f1:.2f} at Threshold = {max_f1_threshold:.2f}')
    plt.legend()
    _save_figure(os.path.join(args.outdir,"recall_curve.png")); plt.close()

    plt.figure()
    plt.plot(df["threshold"], df["precision"], label="Precision", color="blue")
    plt.plot(df["threshold"], df["recall"], label="Recall", color="orange")
    plt.xlabel("Threshold"); plt.ylabel("Score"); plt.title("Precision & Recall Curve")
    plt.xscale("log"); plt.ylim(0,1.05)
    plt.axvline(x=max_f1_threshold, color='r', linestyle='--', label=f'Max F1 = {max_f1:.2f} at Threshold = {max_f1_threshold:.2f}')
    plt.legend()
    _save_figure(os.path.join(args.outdir,"precision_recall_curve_separate.png")); plt.close()

    # PR curve
    plt.figure()
    plt.plot(df["recall"], df["precision"])
    plt.xlabel("Recall"); plt.ylabel("Precision"); plt.title("PR Curve")
    _save_figure(os.path.join(args.outdir,"pr_curve.png")); plt.close()

    # ROC curve
    fpr = df["FP"]/(df["FP"]+df["TN"])
    tpr = df["recall"]
    plt.figure()
    plt.plot(fpr,tpr)
    plt.xlabel("FPR"); plt.ylabel("TPR"); plt.title("ROC Curve")
    _save_figure(os.path.join(args.outdir,"roc_curve.png")); plt.close()

    # Histograms
    plt.figure()
    bins = np.logspace(np.log10(min(snr_all[snr_all>0])), np.log10(max(snr_all)), 50)
    plt.hist(snr_pos,bins=bins,alpha=0.5,label="Pos",density=True)
    plt.hist(snr_neg,bins=bins,alpha=0.5,label="Neg",density=True)
    plt.xscale("log"); plt.yscale("log"); plt.xlabel("SNR"); plt.ylabel("Density")
    plt.legend(); plt.title("SNR Distributions")
    # plt.grid(which="both"); 
    _save_figure(os.path.join(args.outdir,"snr_hist.png")); plt.close()

if __name__=="__main__":
    main()
