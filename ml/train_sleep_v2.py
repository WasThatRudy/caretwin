"""Sleep staging v2: per-night features, night-held-out evaluation, LightGBM and a 1D-CNN + BiGRU.

Trains on Heartrate_sleep_data.csv (per-minute HR + Fitbit sleep stage, 81 nights). That file matches the
raw HR recording to about 1.4 bpm; the fused file used in v1 does not line up with either of the other
exports (see RESULTS.md), so v2 switches source.

Protocol: nights are split into 5 contiguous chronological folds; every night is scored exactly once by
models that never saw it. Early stopping uses validation nights carved from the training nights only.
Staging is offline (the whole night is scored after waking), so features may look both ways in time.

  python train_sleep_v2.py --src EDT-Datasets --out results_v2
  python train_sleep_v2.py --smoke                     # fast sanity run
"""
import os, json, argparse, time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as Fn
import lightgbm as lgb
from sklearn.metrics import (accuracy_score, f1_score, balanced_accuracy_score, cohen_kappa_score,
                             precision_recall_fscore_support, confusion_matrix)

from data import _norm_level, load_all, SLEEP_CLASSES
from models import SleepLSTM

DEVICE = "cpu" if os.environ.get("CARETWIN_CPU") else ("cuda" if torch.cuda.is_available() else "cpu")
NC = len(SLEEP_CLASSES)
ENC = {c: i for i, c in enumerate(SLEEP_CLASSES)}


# ------------------------------------------------------------------ data
def raw_minute_features(hr):
    """Within-minute statistics of the ~1 s raw HR recording (Jun to Oct 2024 only)."""
    s = hr.set_index("ts").bpm
    g = s.resample("1min")
    d = s.diff()
    d[s.index.to_series().diff() > pd.Timedelta(seconds=15)] = np.nan   # successive differences only between close readings
    out = pd.DataFrame({"raw_n": g.count(), "raw_std": g.std(), "raw_range": g.max() - g.min(),
                        "raw_rmssd": (d ** 2).resample("1min").mean() ** 0.5})
    return out[out.raw_n > 0]


def load_nights(src, min_minutes=120, gap_min=90):
    hr, _, _ = load_all(src)
    raw_end = hr.ts.max()
    raw = raw_minute_features(hr)
    d = pd.read_csv(os.path.join(src, "Heartrate_sleep_data.csv"))
    d["ts"] = pd.to_datetime(d["dateTime"], format="%m/%d/%y %H:%M", errors="coerce")
    d["bpm"] = pd.to_numeric(d["bpm"], errors="coerce")
    d["level"] = d["level"].map(_norm_level)
    d = d[d.level.isin(SLEEP_CLASSES) & d.bpm.between(30, 220)].dropna(subset=["ts"])
    d = d.sort_values("ts").drop_duplicates("ts")
    d["sess"] = (d.ts.diff() > pd.Timedelta(minutes=gap_min)).cumsum()
    nights = []
    for _, g in d.groupby("sess"):
        if len(g) < min_minutes:
            continue
        grid = pd.date_range(g.ts.min(), g.ts.max(), freq="1min")
        g2 = g.set_index("ts").reindex(grid)
        obs = g2.bpm.notna().values
        bpm = g2.bpm.interpolate(limit_direction="both").values.astype("float32")
        y = g2.level.map(ENC).fillna(-1).values.astype("int64")  # -1 = unlabeled gap minute
        # verified = inside the raw HR recording, where this file's HR matches the raw series (~1.4 bpm)
        verified = bool(grid[-1] <= raw_end)
        r = raw.reindex(grid)
        nights.append({"start": grid[0], "bpm": bpm, "obs": obs, "y": y, "verified": verified,
                       "raw": {c: r[c].values.astype("float32") for c in raw.columns} if verified else None})
    return nights


def night_features(n, use_raw=False):
    bpm, start = n["bpm"], n["start"]
    T = len(bpm)
    med, sd = float(np.median(bpm)), float(bpm.std() + 1e-6)
    z = (bpm - med) / sd                      # per-night normalization removes baseline drift between nights
    zs = pd.Series(z)
    F = {"hr": bpm, "hr_z": z, "hr_dev": bpm - med, "hr_rank": zs.rank(pct=True).values}
    d1 = np.diff(z, prepend=z[0])
    F["d1"] = d1
    for w in (5, 15, 30, 60):
        r = zs.rolling(w, center=True, min_periods=1)
        F[f"mean{w}"] = r.mean().values
        F[f"std{w}"] = r.std().fillna(0).values
        F[f"min{w}"] = r.min().values
        F[f"max{w}"] = r.max().values
        h = w // 2
        F[f"slope{w}"] = (zs.shift(-h).bfill().ffill() - zs.shift(h).bfill().ffill()).values / w
        F[f"absd1_{w}"] = pd.Series(np.abs(d1)).rolling(w, center=True, min_periods=1).mean().values
    t = np.arange(T, dtype="float32")
    F["t_min"] = t
    F["t_frac"] = t / max(T - 1, 1)           # REM clusters late in the night, deep early
    F["t_to_end"] = T - 1 - t
    clock = ((start.hour * 60 + start.minute + t) / 60.0) % 24
    F["clock_sin"], F["clock_cos"] = np.sin(2 * np.pi * clock / 24), np.cos(2 * np.pi * clock / 24)
    F["night_len"] = np.full(T, T, dtype="float32")
    F["night_hr_med"] = np.full(T, med, dtype="float32")
    F["observed"] = n["obs"].astype("float32")
    if use_raw:  # heart-rate variability from the second-level recording, smoothed over 5 and 15 minutes
        for c, v in n["raw"].items():
            v = pd.Series(v)
            v = v.fillna(0) if c == "raw_n" else v.fillna(v.median()).fillna(0)
            F[c] = v.values
            for w in (5, 15):
                F[f"{c}_m{w}"] = v.rolling(w, center=True, min_periods=1).mean().values
        rm = pd.Series(F["raw_rmssd_m15"])
        F["raw_rmssd_m15_z"] = ((rm - rm.median()) / (rm.std() + 1e-6)).values   # per-night relative HRV
    names = list(F)
    return np.column_stack([np.asarray(F[k], dtype="float32") for k in names]), names


# ------------------------------------------------------------------ metrics
def score(y, p):
    pr, rc, f1, sup = precision_recall_fscore_support(y, p, labels=list(range(NC)), zero_division=0)
    return {"acc": float(accuracy_score(y, p)), "macro_f1": float(f1_score(y, p, average="macro", zero_division=0)),
            "balanced_acc": float(balanced_accuracy_score(y, p)), "kappa": float(cohen_kappa_score(y, p)),
            "per_class": {SLEEP_CLASSES[i]: {"precision": float(pr[i]), "recall": float(rc[i]), "f1": float(f1[i]),
                                             "support": int(sup[i])} for i in range(NC)}}


def stack_rows(nights, feats):
    X = np.concatenate([feats[i] for i in nights]); y = np.concatenate([NIGHTS[i]["y"] for i in nights])
    m = y >= 0
    return X[m], y[m]


# ------------------------------------------------------------------ LightGBM
def macro_f1_eval(y_true, y_pred):
    p = (y_pred.reshape(NC, -1).T if y_pred.ndim == 1 else y_pred).argmax(1)  # older LightGBM passes class-major flat scores
    return "macro_f1", f1_score(y_true, p, average="macro"), True


def fit_lgbm(tr, va, feats, seed, smoke):
    Xtr, ytr = stack_rows(tr, feats); Xva, yva = stack_rows(va, feats)
    m = lgb.LGBMClassifier(n_estimators=60 if smoke else 2000, learning_rate=0.03, num_leaves=31, min_child_samples=40,
                           subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0,
                           class_weight="balanced", random_state=seed, verbose=-1, metric="None")  # stop on macro-F1 only
    m.fit(Xtr, ytr, eval_X=(Xva,), eval_y=(yva,), eval_metric=macro_f1_eval,
          callbacks=[lgb.early_stopping(100, verbose=False)])
    return m


# ------------------------------------------------------------------ 1D-CNN + BiGRU (sequence labelling over the night)
class CNNBiGRU(nn.Module):
    def __init__(self, nin, nc=NC, ch=64, hid=64):
        super().__init__()
        self.inp = nn.Conv1d(nin, ch, 1)
        self.blocks = nn.ModuleList([nn.Sequential(nn.Conv1d(ch, ch, 5, padding=2 * d, dilation=d), nn.BatchNorm1d(ch),
                                                   nn.GELU(), nn.Dropout(0.15)) for d in (1, 2, 4)])
        self.gru = nn.GRU(ch, hid, 2, batch_first=True, bidirectional=True, dropout=0.2)
        self.head = nn.Sequential(nn.Dropout(0.2), nn.Linear(2 * hid, nc))

    def forward(self, x):                      # x: [B, T, F] -> logits [B, T, C]
        h = self.inp(x.transpose(1, 2))
        for b in self.blocks:
            h = h + b(h)                       # residual dilated convs: local HR morphology
        o, _ = self.gru(h.transpose(1, 2))     # bidirectional context across the night
        return self.head(o)


def focal_loss(logits, y, alpha, gamma=2.0):
    m = y >= 0
    logits, y = logits[m], y[m]
    logp = Fn.log_softmax(logits.float(), -1)
    lp = logp.gather(1, y[:, None]).squeeze(1)
    return (-(alpha[y]) * (1 - lp.exp()) ** gamma * lp).mean()


def predict_nights(model, nights, feats, mu, sd):
    model.eval(); out = {}
    with torch.no_grad():
        for i in nights:
            x = torch.tensor((feats[i] - mu) / sd, device=DEVICE)[None]
            out[i] = torch.softmax(model(x).float(), -1)[0].cpu().numpy()
    return out


def fit_cnn(tr, va, feats, seed, smoke, crop=120, steps=16, batch=32):
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    allX = np.concatenate([feats[i] for i in tr]); mu, sd = allX.mean(0), allX.std(0) + 1e-6
    ytr = np.concatenate([NIGHTS[i]["y"] for i in tr]); cnt = np.bincount(ytr[ytr >= 0], minlength=NC)
    alpha = torch.tensor(cnt.sum() / (NC * np.maximum(cnt, 1)), dtype=torch.float32, device=DEVICE)
    alpha = alpha / alpha.mean()
    model = CNNBiGRU(allX.shape[1]).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), 2e-3, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=0.5, patience=6)
    scaler = torch.amp.GradScaler("cuda", enabled=DEVICE == "cuda")
    yva = np.concatenate([NIGHTS[i]["y"] for i in va]); mva = yva >= 0
    best, best_state, wait, hist = -1, None, 0, []
    max_ep, patience = (3, 3) if smoke else (150, 20)
    for ep in range(max_ep):
        model.train()
        for _ in range(steps):
            xs, ys = [], []
            for i in rng.choice(tr, batch):
                T = len(NIGHTS[i]["y"]); s = rng.integers(0, T - crop + 1)
                xs.append((feats[i][s:s + crop] - mu) / sd); ys.append(NIGHTS[i]["y"][s:s + crop])
            x = torch.tensor(np.stack(xs), device=DEVICE); y = torch.tensor(np.stack(ys), device=DEVICE)
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=DEVICE == "cuda"):
                loss = focal_loss(model(x).reshape(-1, NC), y.reshape(-1), alpha)
            opt.zero_grad(); scaler.scale(loss).backward(); scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0); scaler.step(opt); scaler.update()
        P = predict_nights(model, va, feats, mu, sd)
        pva = np.concatenate([P[i] for i in va]).argmax(1)
        f1 = f1_score(yva[mva], pva[mva], average="macro")
        hist.append({"epoch": ep + 1, "loss": float(loss.item()), "val_macro_f1": float(f1)})
        sched.step(f1)
        if f1 > best:
            best, wait = f1, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
            if wait >= patience:
                break
    model.load_state_dict(best_state)
    return model, mu, sd, hist


# ------------------------------------------------------------------ v1 recipe, retrained under the same protocol
def fit_v1_recipe(tr, smoke, L=10, epochs=40):
    torch.manual_seed(42)
    allb = np.concatenate([NIGHTS[i]["bpm"] for i in tr]); bmu, bsd = allb.mean(), allb.std() + 1e-6

    def windows(idx):
        X, Y, keys = [], [], []
        for i in idx:
            n = NIGHTS[i]; T = len(n["y"])
            hour = (((n["start"].hour * 60 + n["start"].minute + np.arange(T)) / 60.0) % 24 / 24.0).astype("float32")
            f = np.stack([(n["bpm"] - bmu) / bsd, hour], 1).astype("float32")
            for t in range(L - 1, T):
                if n["y"][t] >= 0:
                    X.append(f[t - L + 1:t + 1]); Y.append(n["y"][t]); keys.append((i, t))
        return np.array(X, dtype="float32"), np.array(Y, dtype="int64"), keys
    X, Y, _ = windows(tr)
    w = torch.tensor(len(Y) / (NC * np.maximum(np.bincount(Y, minlength=NC), 1)), dtype=torch.float32, device=DEVICE)
    m = SleepLSTM(NC, in_feat=2).to(DEVICE)
    opt = torch.optim.Adam(m.parameters(), 1e-3); lossf = nn.CrossEntropyLoss(weight=w)
    dl = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(torch.tensor(X), torch.tensor(Y)), batch_size=128, shuffle=True)
    for _ in range(2 if smoke else epochs):
        m.train()
        for xb, yb in dl:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            opt.zero_grad(); lossf(m(xb), yb).backward(); opt.step()
    m.eval()
    return m, windows


def main(a):
    global NIGHTS
    os.makedirs(a.out, exist_ok=True); t0 = time.time()
    NIGHTS = load_nights(a.src)
    if a.era in ("verified",) or a.raw:
        NIGHTS = [n for n in NIGHTS if n["verified"]]          # raw-HR features exist only for verified nights
    if a.smoke:
        NIGHTS = [n for n in NIGHTS if n["verified"]][:12] + [n for n in NIGHTS if not n["verified"]][:12]
    feats, names = {}, None
    for i, n in enumerate(NIGHTS):
        feats[i], names = night_features(n, use_raw=a.raw)
    order = sorted(range(len(NIGHTS)), key=lambda i: NIGHTS[i]["start"])
    # test folds: verified nights only (unless this is the all-nights diagnostic); extra nights only ever train
    test_pool = order if a.era == "diag_all" else [i for i in order if NIGHTS[i]["verified"]]
    extra = [i for i in order if i not in test_pool]
    folds = np.array_split(test_pool, a.folds)
    yall = np.concatenate([NIGHTS[i]["y"] for i in test_pool])
    print(f"[sleep_v2:{a.tag}] device={DEVICE} nights={len(NIGHTS)} (test pool {len(test_pool)}, train-only {len(extra)}) "
          f"test-pool labeled minutes={(yall >= 0).sum()} features={len(names)} "
          f"shares={dict(zip(SLEEP_CLASSES, np.round(np.bincount(yall[yall >= 0], minlength=NC) / (yall >= 0).sum(), 3).tolist()))}")

    seeds = [0] if a.smoke else [0, 1, 2]
    pooled = {k: {"y": [], "p": []} for k in ("majority", "v1_recipe_lstm", "lightgbm", "cnn_bigru", "ensemble")}
    per_fold = {k: [] for k in pooled}
    hyp = {}
    hists, importances, best_iters = [], np.zeros(len(names)), []
    for k, te in enumerate(folds):
        te = list(te); pool_tr = [i for i in test_pool if i not in te]
        nva = max(2, int(round(0.15 * len(pool_tr))))
        va = pool_tr[-nva:]                        # validation = the latest training nights from the test pool
        tr = pool_tr[:-nva] + extra
        trv = pool_tr + extra
        yte = np.concatenate([NIGHTS[i]["y"] for i in te]); mte = yte >= 0
        maj = int(np.bincount(np.concatenate([NIGHTS[i]["y"] for i in tr]).clip(0)).argmax())

        # LightGBM
        Plgb = np.zeros((len(yte), NC))
        for s in seeds:
            m = fit_lgbm(tr, va, feats, s, a.smoke)
            Plgb += m.predict_proba(np.concatenate([feats[i] for i in te])) / len(seeds)
            importances += m.booster_.feature_importance("gain"); best_iters.append(int(m.best_iteration_ or m.n_estimators))
        # CNN + BiGRU
        Pcnn = np.zeros((len(yte), NC))
        for s in seeds:
            model, mu, sd, hist = fit_cnn(tr, va, feats, s, a.smoke)
            P = predict_nights(model, te, feats, mu, sd)
            Pcnn += np.concatenate([P[i] for i in te]) / len(seeds); hists.append(hist)
        # v1 recipe
        mv1, windows = fit_v1_recipe(trv, a.smoke)
        Xw, Yw, keys = windows(te)
        with torch.no_grad():
            pv1 = np.concatenate([mv1(torch.tensor(Xw[j:j + 4096], device=DEVICE)).argmax(1).cpu().numpy() for j in range(0, len(Xw), 4096)])

        preds = {"majority": np.full(mte.sum(), maj), "lightgbm": Plgb.argmax(1)[mte], "cnn_bigru": Pcnn.argmax(1)[mte],
                 "ensemble": (Plgb + Pcnn).argmax(1)[mte]}
        for key, p in preds.items():
            pooled[key]["y"].append(yte[mte]); pooled[key]["p"].append(p); per_fold[key].append(score(yte[mte], p))
        pooled["v1_recipe_lstm"]["y"].append(Yw); pooled["v1_recipe_lstm"]["p"].append(pv1); per_fold["v1_recipe_lstm"].append(score(Yw, pv1))
        # keep per-night predictions for hypnogram figures
        off = 0
        for i in te:
            T = len(NIGHTS[i]["y"]); hyp[i] = {"y": NIGHTS[i]["y"], "lgb": Plgb[off:off + T].argmax(1),
                                               "cnn": Pcnn[off:off + T].argmax(1), "ens": (Plgb + Pcnn)[off:off + T].argmax(1)}; off += T
        print(f"  fold {k + 1}/{a.folds}: test nights {len(te)}  macroF1  LGBM {per_fold['lightgbm'][-1]['macro_f1']:.3f}  "
              f"CNN-BiGRU {per_fold['cnn_bigru'][-1]['macro_f1']:.3f}  ens {per_fold['ensemble'][-1]['macro_f1']:.3f}  "
              f"v1-recipe {per_fold['v1_recipe_lstm'][-1]['macro_f1']:.3f}")

    out = {"source": "Heartrate_sleep_data.csv", "config": a.tag, "era": a.era, "raw_hr_features": a.raw,
           "nights": len(NIGHTS), "test_nights": len(test_pool), "train_only_nights": len(extra), "folds": a.folds,
           "seeds": seeds, "labeled_minutes": int((yall >= 0).sum()), "features": names, "models": {}}
    cms = {}
    for key in pooled:
        y = np.concatenate(pooled[key]["y"]); p = np.concatenate(pooled[key]["p"])
        pf = per_fold[key]
        out["models"][key] = {"pooled": score(y, p),
                              "fold_mean": {m: float(np.mean([f[m] for f in pf])) for m in ("acc", "macro_f1", "balanced_acc", "kappa")},
                              "fold_sd": {m: float(np.std([f[m] for f in pf])) for m in ("acc", "macro_f1", "balanced_acc", "kappa")}}
        cms[key] = confusion_matrix(y, p, labels=list(range(NC))).tolist()
    out["confusion_pooled"] = cms
    imp = importances / max(importances.sum(), 1e-9)
    out["lightgbm_feature_importance"] = dict(sorted(zip(names, imp.round(4).tolist()), key=lambda x: -x[1]))
    out["lightgbm_best_iterations"] = best_iters
    out["cnn_epochs_trained"] = [len(h) for h in hists]
    out["runtime_sec"] = round(time.time() - t0, 1)
    json.dump(out, open(os.path.join(a.out, f"sleep_v2_{a.tag}_metrics.json"), "w"), indent=2)
    json.dump({"histories": hists}, open(os.path.join(a.out, f"sleep_v2_{a.tag}_cnn_history.json"), "w"))
    np.savez_compressed(os.path.join(a.out, f"sleep_v2_{a.tag}_hypnograms.npz"),
                        **{f"n{i}_{k}": v for i, d in hyp.items() for k, v in d.items()},
                        starts=np.array([str(NIGHTS[i]["start"]) for i in sorted(hyp)]), ids=np.array(sorted(hyp)))

    if a.save_models:  # final deployable models: every test-pool night, the latest 15% as validation for early stopping
        nva = max(2, int(round(0.15 * len(test_pool))))
        trf, vaf = test_pool[:-nva] + extra, test_pool[-nva:]
        m = fit_lgbm(trf, vaf, feats, 0, a.smoke); m.booster_.save_model(os.path.join(a.out, f"sleep_v2_{a.tag}_lightgbm.txt"))
        model, mu, sd, _ = fit_cnn(trf, vaf, feats, 0, a.smoke)
        torch.save({"state_dict": model.state_dict(), "mu": mu, "sd": sd, "features": names, "classes": SLEEP_CLASSES},
                   os.path.join(a.out, f"sleep_v2_{a.tag}_cnn_bigru.pt"))
    for key in ("majority", "v1_recipe_lstm", "lightgbm", "cnn_bigru", "ensemble"):
        r = out["models"][key]
        print(f"[sleep_v2:{a.tag}] {key:15s} macroF1 {r['fold_mean']['macro_f1']:.3f}±{r['fold_sd']['macro_f1']:.3f}  "
              f"bal-acc {r['fold_mean']['balanced_acc']:.3f}  kappa {r['fold_mean']['kappa']:.3f}  acc {r['fold_mean']['acc']:.3f}")
    print(f"[sleep_v2:{a.tag}] done in {out['runtime_sec']}s")
    return out


def parse():
    p = argparse.ArgumentParser()
    p.add_argument("--src", default="./EDT-Datasets")
    p.add_argument("--out", default="./results_v2")
    p.add_argument("--folds", type=int, default=6)
    p.add_argument("--era", choices=["verified", "all", "diag_all"], default="verified",
                   help="verified: Jun-Oct nights only; all: also train on Nov-Jan nights (test stays verified); "
                        "diag_all: test on every night (diagnostic, inflated by Nov-Jan)")
    p.add_argument("--raw", action="store_true", help="add within-minute HR variability from the ~1 s recording")
    p.add_argument("--tag", default=None)
    p.add_argument("--save-models", action="store_true")
    p.add_argument("--smoke", action="store_true")
    a = p.parse_args()
    if a.smoke:
        a.folds = 3
    a.tag = a.tag or (a.era + ("_raw" if a.raw else ""))
    return a


if __name__ == "__main__":
    main(parse())
