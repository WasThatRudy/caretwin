"""HR forecasting v2: minute-level heart rate 1, 5 and 15 minutes ahead (a new, harder task than v1).

v1 predicted the next reading about one second ahead, where "repeat the last value" is already near-perfect.
v2 resamples the real HR series to 1-minute means, keeps only gap-free stretches, and predicts the change
from the last observed minute at three horizons. Models: persistence and recent-mean baselines, DLinear,
TCN, GRU and Bi-LSTM. Split by time (70/15/15), scaler fit on the training part only, early stopping on
validation MAE, 3 seeds.

  python train_forecaster_v2.py --src EDT-Datasets --out results_v2
"""
import os, json, argparse, time, math
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from data import load_all

DEVICE = "cpu" if os.environ.get("CARETWIN_CPU") else ("cuda" if torch.cuda.is_available() else "cpu")
HORIZONS = [1, 5, 15]


def build(hr, W):
    m = hr.set_index("ts").bpm.resample("1min").mean()
    m = m.interpolate(limit=2, limit_area="inside")          # bridge gaps of at most 2 minutes
    ok = m.notna().values; v = m.values.astype("float32"); t = m.index
    H = max(HORIZONS)
    # a window is valid when its W inputs and the furthest target are all inside one gap-free stretch
    run = np.zeros(len(v), dtype=np.int64)
    for i in range(len(v)):
        run[i] = run[i - 1] + 1 if (ok[i] and i > 0) else int(ok[i])
    ends = np.where(run >= W + H)[0]                          # index of the furthest target
    last = ends - H                                           # last observed input minute
    return v, t, last


def make_xy(v, t, last, W, mu, sd):
    idx = last[:, None] + np.arange(-W + 1, 1)[None]
    z = (v - mu) / sd
    hod = (t.hour.values * 60 + t.minute.values) / 1440.0
    X = np.stack([z[idx], np.sin(2 * np.pi * hod[idx]), np.cos(2 * np.pi * hod[idx])], -1).astype("float32")
    Y = np.stack([(v[last + h] - v[last]) / sd for h in HORIZONS], 1).astype("float32")
    return X, Y


class DLinear(nn.Module):
    """Series decomposition (moving-average trend + remainder), one linear map each (Zeng et al. 2023)."""
    def __init__(self, W, nout, k=15):
        super().__init__()
        self.k = k
        self.trend = nn.Linear(W, nout); self.res = nn.Linear(W, nout)

    def forward(self, x):
        s = x[:, :, 0] - x[:, -1:, 0]                         # relative to the last observed value
        tr = nn.functional.avg_pool1d(nn.functional.pad(s[:, None], (self.k // 2, self.k // 2), mode="replicate"), self.k, 1)[:, 0]
        return self.trend(tr) + self.res(s - tr)


class TCN(nn.Module):
    def __init__(self, nin, nout, ch=48, levels=5):
        super().__init__()
        layers, c = [], nin
        for l in range(levels):
            d = 2 ** l
            layers.append(nn.ModuleDict({"conv": nn.Conv1d(c, ch, 3, dilation=d), "down": nn.Conv1d(c, ch, 1) if c != ch else nn.Identity()}))
            c = ch
        self.layers = nn.ModuleList(layers); self.act = nn.GELU(); self.drop = nn.Dropout(0.1)
        self.head = nn.Linear(ch, nout)

    def forward(self, x):
        h = x.transpose(1, 2)
        for l in self.layers:
            d = l["conv"].dilation[0]
            y = l["conv"](nn.functional.pad(h, (2 * d, 0)))  # causal padding
            h = l["down"](h) + self.drop(self.act(y))
        return self.head(h[:, :, -1])


class RNNHead(nn.Module):
    def __init__(self, nin, nout, kind="gru", bi=False, hid=64):
        super().__init__()
        rnn = nn.GRU if kind == "gru" else nn.LSTM
        self.rnn = rnn(nin, hid, 2, batch_first=True, dropout=0.2, bidirectional=bi)
        self.head = nn.Linear(hid * (2 if bi else 1), nout)

    def forward(self, x):
        o, _ = self.rnn(x)
        return self.head(o[:, -1])


def train(model, Xtr, Ytr, Xva, Yva, seed, smoke, batch=256):
    torch.manual_seed(seed)
    model = model.to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), 1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=3)
    lossf = nn.HuberLoss(delta=1.0)
    dl = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(torch.tensor(Xtr), torch.tensor(Ytr)), batch_size=batch, shuffle=True)
    Xv, Yv = torch.tensor(Xva, device=DEVICE), torch.tensor(Yva, device=DEVICE)
    best, state, wait, hist = 1e9, None, 0, []
    for ep in range(2 if smoke else 40):
        model.train(); tot = 0.0
        for xb, yb in dl:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            opt.zero_grad(); loss = lossf(model(xb), yb); loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); tot += loss.item() * len(xb)
        model.eval()
        with torch.no_grad():
            mae = float((model(Xv) - Yv).abs().mean())
        sched.step(mae); hist.append({"epoch": ep + 1, "train_huber": tot / len(Xtr), "val_mae": mae})
        if mae < best - 1e-5:
            best, wait, state = mae, 0, {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
            if wait >= 6:
                break
    model.load_state_dict(state); model.eval()
    return model, hist


def predict(model, X):
    with torch.no_grad():
        return np.concatenate([model(torch.tensor(X[i:i + 8192], device=DEVICE)).cpu().numpy() for i in range(0, len(X), 8192)])


def metrics(P, Y, sd, base_rmse=None):
    out = {}
    for j, h in enumerate(HORIZONS):
        e = (P[:, j] - Y[:, j]) * sd
        r = float(np.sqrt((e ** 2).mean()))
        out[f"{h}min"] = {"mae_bpm": round(float(np.abs(e).mean()), 3), "rmse_bpm": round(r, 3)}
        if base_rmse is not None:
            out[f"{h}min"]["skill_vs_persistence"] = round(1 - r / base_rmse[f"{h}min"]["rmse_bpm"], 4)
    return out


def main(a):
    os.makedirs(a.out, exist_ok=True); t0 = time.time()
    hr, _, _ = load_all(a.src)
    v, t, last = build(hr, a.window)
    n = len(last); i1, i2 = int(0.70 * n), int(0.85 * n)
    tr, va, te = last[:i1], last[i1 + a.window:i2], last[i2 + a.window:]   # drop windows that overlap the next split
    trmin = np.unique((tr[:, None] + np.arange(-a.window + 1, 1)[None]).ravel())
    mu, sd = float(v[trmin].mean()), float(v[trmin].std())                  # scaler from training minutes only
    Xtr, Ytr = make_xy(v, t, tr, a.window, mu, sd); Xva, Yva = make_xy(v, t, va, a.window, mu, sd); Xte, Yte = make_xy(v, t, te, a.window, mu, sd)
    if a.smoke:
        Xtr, Ytr = Xtr[:3000], Ytr[:3000]
    print(f"[forecast_v2] device={DEVICE} minutes={len(v)} windows train/val/test={len(Xtr)}/{len(Xva)}/{len(Xte)} sd={sd:.2f}")

    res = {"task": "minute-level HR change, horizons " + ", ".join(f"{h} min" for h in HORIZONS), "window_min": a.window,
           "train_n": len(Xtr), "val_n": len(Xva), "test_n": len(Xte), "std_bpm": round(sd, 2),
           "test_period": [str(t[te[0]]), str(t[te[-1]])], "models": {}}
    base = metrics(np.zeros_like(Yte), Yte, sd)
    res["models"]["persistence"] = base
    mean15 = ((Xte[:, -15:, 0] - Xte[:, -1:, 0]).mean(1, keepdims=True)).repeat(len(HORIZONS), 1)  # recent-mean baseline
    res["models"]["mean_last15"] = metrics(mean15, Yte, sd, base)

    makers = {"dlinear": lambda: DLinear(a.window, len(HORIZONS)), "tcn": lambda: TCN(3, len(HORIZONS)),
              "gru": lambda: RNNHead(3, len(HORIZONS), "gru"), "bilstm": lambda: RNNHead(3, len(HORIZONS), "lstm", bi=True)}
    seeds = [0] if a.smoke else [0, 1, 2]
    hists, preds = {}, {}
    for name, mk in makers.items():
        runs, P = [], 0
        for s in seeds:
            m, h = train(mk(), Xtr, Ytr, Xva, Yva, s, a.smoke)
            p = predict(m, Xte); P = P + p / len(seeds)
            runs.append(metrics(p, Yte, sd, base)); hists.setdefault(name, []).append(h)
            if s == seeds[0]:
                torch.save(m.state_dict(), os.path.join(a.out, f"forecaster_v2_{name}.pt"))
        res["models"][name] = {hz: {k: round(float(np.mean([r[hz][k] for r in runs])), 4) for k in runs[0][hz]} for hz in runs[0]}
        res["models"][name + "_sd"] = {hz: {k: round(float(np.std([r[hz][k] for r in runs])), 4) for k in runs[0][hz]} for hz in runs[0]}
        preds[name] = P
        print(f"  {name:8s} " + "  ".join(f"{hz}: RMSE {res['models'][name][hz]['rmse_bpm']:.2f} skill {res['models'][name][hz]['skill_vs_persistence']:+.3f}" for hz in res["models"][name]))
    print("  persistence " + "  ".join(f"{hz}: RMSE {base[hz]['rmse_bpm']:.2f}" for hz in base))
    res["runtime_sec"] = round(time.time() - t0, 1)
    json.dump(res, open(os.path.join(a.out, "forecaster_v2_metrics.json"), "w"), indent=2)
    json.dump(hists, open(os.path.join(a.out, "forecaster_v2_history.json"), "w"))
    k = min(600, len(Yte))
    np.savez_compressed(os.path.join(a.out, "forecaster_v2_test_preds.npz"), y=Yte[:k] * sd, last=Xte[:k, -1, 0] * sd + mu,
                        **{n: p[:k] * sd for n, p in preds.items()})
    return res


def parse():
    p = argparse.ArgumentParser()
    p.add_argument("--src", default="./EDT-Datasets")
    p.add_argument("--out", default="./results_v2")
    p.add_argument("--window", type=int, default=60)
    p.add_argument("--smoke", action="store_true")
    return p.parse_args()


if __name__ == "__main__":
    main(parse())
