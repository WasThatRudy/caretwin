"""Figures for the v2 retrain, drawn from results_v2/*.json|npz (no retraining).

  python evaluate_v2.py --res results_v2 --v1 results
"""
import os, json, argparse
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

from data import SLEEP_CLASSES

BLUE, ORANGE, AQUA, YELLOW, VIOLET = "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#4a3aa7"
GRAY, INK, INK2, SURF = "#9b9a95", "#0b0b0b", "#52514e", "#fcfcfb"
SEQ = LinearSegmentedColormap.from_list("seq", ["#f4f8fd", "#cde2fb", "#86b6ef", "#2a78d6", "#1c5cab", "#0d366b"])
plt.rcParams.update({
    "figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF,
    "axes.edgecolor": "#c9c8c3", "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "text.color": INK, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": "#e8e7e3", "grid.linewidth": 0.8, "axes.axisbelow": True,
    "font.size": 9.5, "axes.titlesize": 10.5, "axes.titleweight": "bold", "legend.frameon": False, "lines.linewidth": 2,
})
LABEL = {"majority": "Majority baseline", "v1_recipe_lstm": "v1 recipe (LSTM)", "lightgbm": "LightGBM",
         "cnn_bigru": "1D-CNN + BiGRU", "ensemble": "Ensemble (LGBM + CNN)"}
COLOR = {"majority": GRAY, "v1_recipe_lstm": BLUE, "lightgbm": AQUA, "cnn_bigru": ORANGE, "ensemble": VIOLET}


def save(fig, out, name):
    fig.tight_layout(); fig.savefig(os.path.join(out, name), dpi=160); plt.close(fig)


def sleep_figs(res, out, tag):
    S = json.load(open(os.path.join(res, f"sleep_v2_{tag}_metrics.json")))
    M = S["models"]; keys = list(LABEL)
    best = max(["lightgbm", "cnn_bigru", "ensemble"], key=lambda k: M[k]["fold_mean"]["macro_f1"])

    # 1. model comparison under the night-held-out protocol
    mets = [("macro_f1", "macro-F1"), ("balanced_acc", "balanced acc"), ("kappa", "Cohen's kappa"), ("acc", "accuracy")]
    fig, ax = plt.subplots(figsize=(10, 3.9)); x = np.arange(len(mets)); w = 0.16
    for j, k in enumerate(keys):
        vals = [M[k]["fold_mean"][m] for m, _ in mets]; err = [M[k]["fold_sd"][m] for m, _ in mets]
        ax.bar(x + (j - 2) * w, vals, w * 0.9, yerr=err, capsize=2, error_kw={"lw": 0.8, "ecolor": INK2}, color=COLOR[k], label=LABEL[k])
        if k == best:
            for xi, v in zip(x, vals):
                ax.text(xi + (j - 2) * w, v + 0.03, f"{v:.2f}", ha="center", fontsize=8, color=INK2)
    ax.set_xticks(x, [l for _, l in mets]); ax.set_ylim(0, 1.0)
    ax.set_title(f"Sleep staging v2: {S['test_nights']} verified nights, each tested once ({S['folds']} chronological folds, mean ± sd)")
    ax.legend(fontsize=8, ncol=5, loc="upper center", bbox_to_anchor=(0.5, -0.1))
    save(fig, out, "fig_v2_sleep_models.png")

    # 2. pooled confusion matrix of the best model
    cm = np.array(S["confusion_pooled"][best]); cmn = cm / cm.sum(1, keepdims=True).clip(min=1)
    fig, ax = plt.subplots(figsize=(4.9, 4.3))
    im = ax.imshow(cmn, cmap=SEQ, vmin=0, vmax=1); ax.grid(False)
    for i in range(4):
        for j in range(4):
            ax.text(j, i, f"{cmn[i, j]:.2f}\n({cm[i, j]})", ha="center", va="center", fontsize=8.5, color="white" if cmn[i, j] > 0.55 else INK)
    ax.set_xticks(range(4), SLEEP_CLASSES); ax.set_yticks(range(4), SLEEP_CLASSES)
    ax.set_xlabel("predicted stage"); ax.set_ylabel("true stage")
    ax.set_title(f"{LABEL[best]}, all test nights pooled"); fig.colorbar(im, ax=ax, fraction=0.046, label="share of true stage")
    save(fig, out, "fig_v2_sleep_confusion.png")

    # 3. per-stage F1: v1 recipe vs best v2 (same protocol)
    fig, ax = plt.subplots(figsize=(6.4, 3.4)); x = np.arange(4)
    for j, k in enumerate(["v1_recipe_lstm", best]):
        vals = [M[k]["pooled"]["per_class"][c]["f1"] for c in SLEEP_CLASSES]
        ax.bar(x + (j - 0.5) * 0.36, vals, 0.33, color=COLOR[k], label=LABEL[k])
        for xi, v in zip(x, vals):
            ax.text(xi + (j - 0.5) * 0.36, v + 0.015, f"{v:.2f}", ha="center", fontsize=8, color=INK2)
    sup = M[best]["pooled"]["per_class"]
    ax.set_xticks(x, [f"{c}\n(n={sup[c]['support']})" for c in SLEEP_CLASSES]); ax.set_ylim(0, 1.0)
    ax.set_ylabel("F1 on held-out nights"); ax.set_title("Per-stage F1, before vs after"); ax.legend(fontsize=8)
    save(fig, out, "fig_v2_sleep_perstage.png")

    # 4. hypnograms for two held-out nights (median and best macro-F1 of the best model)
    H = np.load(os.path.join(res, f"sleep_v2_{tag}_hypnograms.npz")); ids = H["ids"]; starts = H["starts"]
    htag = {"lightgbm": "lgb", "cnn_bigru": "cnn", "ensemble": "ens"}[best]
    from sklearn.metrics import f1_score
    sc = []
    for i in ids:
        y, p = H[f"n{i}_y"], H[f"n{i}_{htag}"]; m = y >= 0
        if m.sum() > 180:
            sc.append((f1_score(y[m], p[m], average="macro"), i))
    sc.sort()
    pick = [sc[len(sc) // 2], sc[-1]]
    depth = {0: 0, 1: 1, 2: 2, 3: 3}   # deep at the bottom, wake on top (matches the tick labels below)
    fig, axs = plt.subplots(2, 1, figsize=(10, 4.6), sharey=True)
    for ax, (f1v, i) in zip(axs, pick):
        y, p = H[f"n{i}_y"], H[f"n{i}_{htag}"]; t = np.arange(len(y)) / 60
        yd = np.array([depth.get(int(v), np.nan) if v >= 0 else np.nan for v in y]); pd_ = np.array([depth[int(v)] for v in p])
        ax.step(t, yd, where="post", color=BLUE, lw=1.6, label="Fitbit stage (truth)")
        ax.step(t, pd_ + 0.08, where="post", color=ORANGE, lw=1.2, alpha=0.9, label=f"{LABEL[best]} prediction")
        ax.set_yticks([0, 1, 2, 3], ["deep", "light", "REM", "wake"])
        ax.set_title(f"Night of {str(starts[list(ids).index(i)])[:10]}, macro-F1 {f1v:.2f}", fontsize=9.5)
        ax.set_xlabel("hours since recording start"); ax.grid(axis="y", visible=False)
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, fontsize=8, ncol=2, loc="lower center", frameon=False)
    fig.suptitle("Hypnograms on held-out nights (median and best night)", fontweight="bold", fontsize=10.5)
    fig.tight_layout(rect=(0, 0.06, 1, 1)); fig.savefig(os.path.join(out, "fig_v2_sleep_hypnograms.png"), dpi=160); plt.close(fig)

    # 5. LightGBM feature importance
    imp = list(S["lightgbm_feature_importance"].items())[:15][::-1]
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    ax.barh([k for k, _ in imp], [v for _, v in imp], color=AQUA)
    ax.set_xlabel("share of total split gain"); ax.set_title("What LightGBM uses (top 15 features)"); ax.grid(axis="y", visible=False)
    save(fig, out, "fig_v2_sleep_importance.png")

    # 6. CNN validation curves
    Hh = json.load(open(os.path.join(res, f"sleep_v2_{tag}_cnn_history.json")))["histories"]
    fig, ax = plt.subplots(figsize=(6.4, 3.2))
    for h in Hh:
        ax.plot([e["epoch"] for e in h], [e["val_macro_f1"] for e in h], color=ORANGE, lw=1, alpha=0.45)
    ax.set_xlabel("epoch"); ax.set_ylabel("validation macro-F1"); ax.set_title(f"1D-CNN + BiGRU early stopping ({len(Hh)} runs: {S['folds']} folds × 3 seeds)")
    save(fig, out, "fig_v2_sleep_cnn_curves.png")
    return best


def audit_fig(src, out):
    import pandas as pd
    from data import load_all, _norm_level
    hr, _, _ = load_all(src)
    d = pd.read_csv(os.path.join(src, "Heartrate_sleep_data.csv"))
    d["ts"] = pd.to_datetime(d.dateTime, format="%m/%d/%y %H:%M"); d["level"] = d.level.map(_norm_level)
    d = d[d.level.isin(SLEEP_CLASSES)]
    end = hr.ts.max()
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.4), sharex=True)
    cols = dict(zip(SLEEP_CLASSES, [BLUE, AQUA, ORANGE, YELLOW]))
    bins = np.arange(40, 111, 1.5)
    stats = {}
    for ax, (lab, m) in zip(axs, [(f"Jun to Oct 2024: verified against the raw HR recording", d.ts <= end),
                                  (f"Nov 2024 to Jan 2025: no raw recording to check against", d.ts > end)]):
        for c in SLEEP_CLASSES:
            v = d[m & (d.level == c)].bpm
            ax.hist(v, bins=bins, density=True, histtype="step", lw=1.8, color=cols[c], label=f"{c} ({v.mean():.1f} ± {v.std():.1f})")
        ax.set_title(lab, fontsize=9.5); ax.set_xlabel("heart rate (bpm)"); ax.set_yticks([]); ax.legend(fontsize=7.5, title="stage (mean ± sd bpm)", title_fontsize=7.5)
        stats[lab] = {c: [round(float(d[m & (d.level == c)].bpm.mean()), 1), round(float(d[m & (d.level == c)].bpm.std()), 1)] for c in SLEEP_CLASSES}
    fig.suptitle("Heartrate_sleep_data.csv: heart rate by sleep stage in the two periods", fontweight="bold", fontsize=10.5)
    save(fig, out, "fig_v2_data_audit.png")
    json.dump(stats, open(os.path.join(out, "data_audit.json"), "w"), indent=2)


def configs_fig(res, out):
    cfg = [("verified", "Verified nights,\nminute HR"), ("verified_raw", "Verified nights,\n+ HRV from raw HR"),
           ("all", "+ Nov-Jan nights\nin training"), ("diag_all", "Diagnostic: Nov-Jan\nnights also tested")]
    cfg = [(t, l) for t, l in cfg if os.path.exists(os.path.join(res, f"sleep_v2_{t}_metrics.json"))]
    keys = list(LABEL)
    fig, ax = plt.subplots(figsize=(10, 3.9)); x = np.arange(len(cfg)); w = 0.16
    for j, k in enumerate(keys):
        vals, err = [], []
        for t, _ in cfg:
            M = json.load(open(os.path.join(res, f"sleep_v2_{t}_metrics.json")))["models"][k]
            vals.append(M["fold_mean"]["macro_f1"]); err.append(M["fold_sd"]["macro_f1"])
        ax.bar(x + (j - 2) * w, vals, w * 0.9, yerr=err, capsize=2, error_kw={"lw": 0.8, "ecolor": INK2}, color=COLOR[k], label=LABEL[k])
    if cfg and cfg[-1][0] == "diag_all":
        ax.axvspan(len(cfg) - 1.5, len(cfg) - 0.5, color="#f3e9e4", zorder=0)
        ax.text(len(cfg) - 1, 0.04, "inflated: not a result", ha="center", va="bottom", fontsize=8, color=INK,
                bbox={"facecolor": SURF, "edgecolor": "none", "pad": 2})
    ax.set_xticks(x, [l for _, l in cfg]); ax.set_ylim(0, 1.0); ax.set_ylabel("macro-F1 (mean ± sd over folds)")
    ax.set_title("Sleep staging macro-F1 by training setup (test nights: verified Jun to Oct only, except the diagnostic)")
    ax.legend(fontsize=8, ncol=5, loc="upper center", bbox_to_anchor=(0.5, -0.17))
    save(fig, out, "fig_v2_sleep_configs.png")


def forecast_figs(res, out):
    R = json.load(open(os.path.join(res, "forecaster_v2_metrics.json"))); M = R["models"]
    hz = list(M["persistence"]); hs = [int(h.replace("min", "")) for h in hz]
    names = [("persistence", "Persistence", GRAY), ("mean_last15", "Mean of last 15 min", YELLOW), ("dlinear", "DLinear", BLUE),
             ("tcn", "TCN", AQUA), ("gru", "GRU", VIOLET), ("bilstm", "Bi-LSTM", ORANGE)]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3.6))
    for k, lab, col in names:
        a1.plot(hs, [M[k][h]["rmse_bpm"] for h in hz], marker="o", ms=5, color=col, label=lab, ls="--" if k in ("persistence", "mean_last15") else "-")
    a1.set_xticks(hs, [f"+{h} min" for h in hs]); a1.set_ylabel("RMSE (bpm)"); a1.set_title("Forecast error by horizon (test period)")
    a1.legend(fontsize=7.5)
    x = np.arange(len(hz)); w = 0.18
    for j, (k, lab, col) in enumerate(names[1:]):
        vals = [M[k][h]["skill_vs_persistence"] * 100 for h in hz]
        err = [M.get(k + "_sd", {}).get(h, {}).get("skill_vs_persistence", 0) * 100 for h in hz]
        a2.bar(x + (j - 2) * w, vals, w * 0.9, yerr=err, capsize=2, error_kw={"lw": 0.8, "ecolor": INK2}, color=col, label=lab)
        for xi, v in zip(x, vals):
            if v < -12:  # keep the axis readable; label the clipped bar instead
                a2.text(xi + (j - 2) * w, -11.5, f"{v:.0f}%", ha="center", va="bottom", fontsize=7.5, color=INK, rotation=90)
    a2.set_ylim(-12, max(18, a2.get_ylim()[1]))
    a2.axhline(0, color=INK2, lw=0.8)
    a2.set_xticks(x, [f"+{h} min" for h in hs]); a2.set_ylabel("RMSE reduction vs persistence (%)")
    a2.set_title("Skill over persistence (higher is better)")
    save(fig, out, "fig_v2_forecast_horizons.png")

    P = np.load(os.path.join(res, "forecaster_v2_test_preds.npz"))
    best = max(["dlinear", "tcn", "gru", "bilstm"], key=lambda k: M[k]["15min"]["skill_vs_persistence"])
    fig, axs = plt.subplots(1, 3, figsize=(11, 3.0), sharey=False)
    k = min(300, len(P["y"]))
    for j, (ax, h) in enumerate(zip(axs, hs)):
        actual = P["last"][:k] + P["y"][:k, j]
        ax.plot(np.arange(k), actual, color=BLUE, lw=1.3, label="actual")
        ax.plot(np.arange(k), P["last"][:k] + P[best][:k, j], color=ORANGE, lw=1.1, ls="--", label=dict((n, l) for n, l, _ in names)[best])
        ax.set_title(f"+{h} min ahead"); ax.set_xlabel("test window (1 min apart)")
    axs[0].set_ylabel("heart rate (bpm)"); axs[0].legend(fontsize=8)
    save(fig, out, "fig_v2_forecast_examples.png")
    return best


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--res", default="./results_v2")
    p.add_argument("--src", default="./EDT-Datasets")
    p.add_argument("--sleep-tag", default="verified_raw")
    a = p.parse_args()
    out = a.res
    audit_fig(a.src, out)
    configs_fig(a.res, out)
    if os.path.exists(os.path.join(a.res, f"sleep_v2_{a.sleep_tag}_metrics.json")):
        print("[eval_v2] best sleep model:", sleep_figs(a.res, out, a.sleep_tag))
    if os.path.exists(os.path.join(a.res, "forecaster_v2_metrics.json")):
        print("[eval_v2] best forecaster at 15 min:", forecast_figs(a.res, out))


if __name__ == "__main__":
    main()
