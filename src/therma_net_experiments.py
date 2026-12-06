# %% [markdown]
# # THERMA-Net: Leakage-free, uncertainty-calibrated PMSM temperature estimation
# **Paper:** IEEE Access manuscript (Electrical Engineering track). **Dataset:** Paderborn University *Electric Motor Temperature* (Kaggle `wkirgsn/electric-motor-temperature`, file `measures_v2.csv`, 185 h, 2 Hz, 69 profiles).
#
# **What this notebook does**
# 1. **Leakage ladder.** L0 is a random row split with a global scaler (leaky, common in the literature). L1 is the canonical profile hold-out (test 60, 62, 74; val 65, 72). L2 is grouped k-fold over **all** profiles (FULL mode only), which gives out-of-fold estimates for every profile.
# 2. **Baselines.** Ridge, LightGBM and MLP on causal EWMA features (Kirchgässner-style), a GRU state-space model, and the original Thermal Neural Network (TNN).
# 3. **Proposed THERMA-Net.** A TNN with (i) a physics-structured loss sub-network (copper loss with temperature-dependent resistance, hysteresis and eddy iron loss, magnet eddy loss, plus a small gated residual), (ii) initial-state perturbation training for robustness to wrong initial temperatures, and (iii) a heteroscedastic σ head with split-conformal calibration on held-out profiles, which gives per-node prediction intervals.
# 4. **Evaluation.** MSE (K²), MAE, max |error| (functional safety), R², interval coverage, width and Winkler score, stress tests (initial-state error ±10 K, coolant-sensor bias +3 K, 2 % current noise), cost (parameters, CPU latency per step), Wilcoxon tests with Holm correction (L2), and loss attribution.
#
# **v3 changes after the v2 QUICK run:** THERMA-Net = physics-structured losses + residual penalty (initial-state augmentation added nothing, so it is now the ablation `THERMA-aug`); TNN/THERMA cells train on CPU (≈4–5× faster than a T4 for these tiny cells); L0 is also scored on the rows of the canonical test profiles so it compares like-for-like with L1; FULL keeps 0.125 Hz (dt = 4 s, far below the thermal time constants) with 100 epochs + early stopping; ablations run for the first seed only, so FULL fits in about 8–10 h of Colab time (cached per run, so it can resume). Results go to `PMSM_THERMA_v3`.
#
# **v2 changes (kept):** L0 uses the same causal EWMA features as L1/L2; physics coefficients start higher; LR scheduler; ablations; 5 % current noise.
#
# **How to run:** Runtime → GPU (T4). Leave `MODE="QUICK"` for a first pass (~30–45 min), then `MODE="FULL"` for the paper. Mount Google Drive so that finished runs are cached and a disconnect does not lose them.

# %%
MODE = "FULL"           # "QUICK" or "FULL"  (set to FULL for the paper)
USE_DRIVE = True        # cache results to Google Drive (recommended for FULL)

import os, sys, json, time, glob, math, warnings, platform, zipfile
warnings.filterwarnings("ignore")
IN_COLAB = "google.colab" in sys.modules
if IN_COLAB:
    os.system("pip -q install lightgbm kagglehub")
    if USE_DRIVE:
        from google.colab import drive
        drive.mount("/content/drive")

import numpy as np, pandas as pd
import torch, torch.nn as nn, torch.nn.functional as F
import lightgbm as lgb
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from scipy.stats import wilcoxon
import matplotlib
matplotlib.use("Agg") if not IN_COLAB else None
import matplotlib.pyplot as plt

DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
CFG = {
    "QUICK": dict(ds=8, seeds=[0], seeds_L2=[], epochs_seq=30, patience=8, chunk=128,
                  lgbm_trees=300, mlp_epochs=8, levels=["L0", "L1"], folds=5, sigma_epochs=4),
    "FULL":  dict(ds=8, seeds=[0, 1, 2], seeds_L2=[0], epochs_seq=100, patience=15, chunk=128,
                  lgbm_trees=800, mlp_epochs=25, levels=["L0", "L1", "L2"], folds=5, sigma_epochs=8),
}[MODE]
if os.environ.get("PMSM_SMOKE"):          # tiny settings for a code smoke test only
    CFG.update(epochs_seq=2, patience=2, lgbm_trees=20, mlp_epochs=1, sigma_epochs=1,
               levels=["L0", "L1", "L2"], seeds_L2=[0], folds=3)
    if os.environ.get("PMSM_EPOCHS"): CFG.update(epochs_seq=int(os.environ["PMSM_EPOCHS"]), patience=99)
ALPHA = 0.10                               # 90 % prediction intervals
LAM_RES = 0.005                            # penalty on the residual (non-physical) loss share in THERMA-Net
DT = 0.5 * CFG["ds"]                       # seconds per step after down-sampling
BASE = "/content/drive/MyDrive/PMSM_THERMA_v3" if (IN_COLAB and USE_DRIVE) else os.environ.get("PMSM_OUT", "pmsm_results_v3")
OUT = os.path.join(BASE, MODE); os.makedirs(os.path.join(OUT, "runs"), exist_ok=True); os.makedirs(os.path.join(OUT, "figs"), exist_ok=True)
print("device:", DEV, "| mode:", MODE, "| step dt =", DT, "s | out:", OUT)

def set_seed(s):
    np.random.seed(s); torch.manual_seed(s)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(s)

# %% [markdown]
# ## 1. Data

# %%
TARGETS = ["pm", "stator_yoke", "stator_tooth", "stator_winding"]
RAW_IN = ["ambient", "coolant", "u_d", "u_q", "motor_speed", "i_d", "i_q"]   # torque excluded (not measured in vehicles)

def find_csv():
    for c in [os.environ.get("PMSM_CSV", ""), "/content/measures_v2.csv", "measures_v2.csv"]:
        if c and os.path.exists(c): return c
    import kagglehub
    d = kagglehub.dataset_download("wkirgsn/electric-motor-temperature")
    hits = glob.glob(os.path.join(d, "**", "measures_v2.csv"), recursive=True)
    if not hits: raise FileNotFoundError("measures_v2.csv not found: upload it to /content/")
    return hits[0]

CSV = find_csv()
raw = pd.read_csv(CSV)
raw["t"] = raw.groupby("profile_id").cumcount()
raw = raw.sort_values(["profile_id", "t"]).reset_index(drop=True)
print(raw.shape, "profiles:", raw.profile_id.nunique(), "| hours:", round(len(raw) / 2 / 3600, 1))

def downsample(df, ds):
    return df[df["t"] % ds == 0].copy().assign(t=lambda d: d.groupby("profile_id").cumcount()).reset_index(drop=True)

def add_feats(df):
    df = df.copy()
    df["i_s"] = np.sqrt(df.i_d ** 2 + df.i_q ** 2)
    df["u_s"] = np.sqrt(df.u_d ** 2 + df.u_q ** 2)
    df["P_el"] = 1.5 * (df.u_d * df.i_d + df.u_q * df.i_q)
    df["i_s2"] = df.i_s ** 2
    df["w_is"] = df.motor_speed * df.i_s
    return df

IN = RAW_IN + ["i_s", "u_s", "P_el", "i_s2", "w_is"]
DATA = add_feats(downsample(raw, CFG["ds"]))
PIDS = np.array(sorted(DATA.profile_id.unique()))
print("after down-sampling:", DATA.shape)

SPANS = [max(2, s // CFG["ds"]) for s in (1320, 3360, 6360, 9480)]   # EWMA spans from Kirchgässner et al., rescaled

def ewma(df, leaky=False):
    parts = [df[IN].reset_index(drop=True)]
    for s in SPANS:
        if leaky:   # ignores profile boundaries (leaky variant)
            e = df[IN].ewm(span=s, adjust=True).mean()
        else:       # causal, restarts at every profile
            e = df.groupby("profile_id")[IN].transform(lambda x: x.ewm(span=s, adjust=True).mean())
        parts.append(e.reset_index(drop=True).add_suffix(f"_ew{s}"))
    return pd.concat(parts, axis=1)

EW_CAUSAL = ewma(DATA)

# %% [markdown]
# ## 2. Splits (leakage ladder)

# %%
CANON_TEST, CANON_VAL = [60, 62, 74], [65, 72]   # canonical split used by Kirchgässner et al.

def pick(rng, pool, k):
    pool = list(pool); return list(rng.choice(pool, size=min(k, len(pool)), replace=False))

def splits(level, seed):
    rng = np.random.default_rng(seed)
    if level == "L1":
        test = [p for p in CANON_TEST if p in PIDS] or pick(rng, PIDS, 3)
        rest = [p for p in PIDS if p not in test]
        val = [p for p in CANON_VAL if p in rest] or pick(rng, rest, 2)
        cal = pick(rng, [p for p in rest if p not in val], 4)
        tr = [p for p in rest if p not in val + cal]
        yield 0, dict(train=tr, val=val, cal=cal, test=test)
    elif level == "L2":
        perm = rng.permutation(PIDS)
        for f, (a, b) in enumerate(GroupKFold(CFG["folds"]).split(perm, groups=perm)):
            test = list(perm[b]); rest = list(perm[a])
            val = pick(rng, rest, 4); cal = pick(rng, [p for p in rest if p not in val], 4)
            tr = [p for p in rest if p not in val + cal]
            yield f, dict(train=tr, val=val, cal=cal, test=test)

# %% [markdown]
# ## 3. Static baselines on EWMA features

# %%
class Scaler:
    def fit(self, X): self.m = X.mean(0); self.s = X.std(0) + 1e-8; return self
    def __call__(self, X): return (X - self.m) / self.s

class StaticModel:
    seq = False
    def __init__(self, kind, seed): self.kind, self.seed = kind, seed
    def fit(self, Xtr, Ytr, Xva, Yva):
        set_seed(self.seed); self.sx = Scaler().fit(Xtr); Xtr, Xva = self.sx(Xtr), self.sx(Xva)
        if self.kind == "Ridge":
            self.m = Ridge(alpha=1.0).fit(Xtr, Ytr)
        elif self.kind == "LightGBM":
            self.m = [lgb.LGBMRegressor(n_estimators=CFG["lgbm_trees"], learning_rate=0.05, num_leaves=63,
                                        subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                                        random_state=self.seed, verbose=-1).fit(Xtr, Ytr[:, k]) for k in range(Ytr.shape[1])]
        elif self.kind == "MLP":
            self.m = nn.Sequential(nn.Linear(Xtr.shape[1], 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 4)).to(DEV)
            opt = torch.optim.Adam(self.m.parameters(), 1e-3)
            Xt, Yt = torch.tensor(Xtr, dtype=torch.float32), torch.tensor(Ytr / 100.0, dtype=torch.float32)
            Xv, Yv = torch.tensor(Xva, dtype=torch.float32, device=DEV), torch.tensor(Yva / 100.0, dtype=torch.float32, device=DEV)
            best, bstate = 1e9, None
            for ep in range(CFG["mlp_epochs"]):
                self.m.train()
                for idx in torch.randperm(len(Xt)).split(4096):
                    loss = F.mse_loss(self.m(Xt[idx].to(DEV)), Yt[idx].to(DEV)); opt.zero_grad(); loss.backward(); opt.step()
                self.m.eval()
                with torch.no_grad(): v = F.mse_loss(self.m(Xv), Yv).item()
                if v < best: best, bstate = v, {k: x.clone() for k, x in self.m.state_dict().items()}
            self.m.load_state_dict(bstate)
        return self
    def predict(self, X):
        X = self.sx(X)
        if self.kind == "Ridge": return self.m.predict(X)
        if self.kind == "LightGBM": return np.stack([m.predict(X) for m in self.m], 1)
        with torch.no_grad(): return self.m(torch.tensor(X, dtype=torch.float32, device=DEV)).cpu().numpy() * 100.0
    def n_params(self):
        if self.kind == "Ridge": return int(self.m.coef_.size + self.m.intercept_.size)
        if self.kind == "LightGBM": return int(sum(m.booster_.num_trees() * (2 * 63 - 1) for m in self.m))  # approx. nodes
        return int(sum(p.numel() for p in self.m.parameters()))

# %% [markdown]
# ## 4. State-space models: GRU, TNN and THERMA-Net
# Temperatures are handled in units of 100 °C inside the networks. Every model receives the measured temperatures at the start of a profile (as in the TNN benchmark) and then runs open-loop from the electrical inputs, ambient and coolant only.

# %%
N_NODES, N_FIX = 4, 2   # 4 estimated nodes; ambient and coolant are measured boundary nodes

class TNNCell(nn.Module):
    """Thermal neural network (Kirchgässner et al.): learned conductances, losses and inverse capacitances."""
    def __init__(self, n_in, hidden=16, physics=False):
        super().__init__()
        n_all = N_NODES + N_FIX
        pairs = [(i, j) for i in range(n_all) for j in range(i + 1, n_all) if i < N_NODES]
        A = torch.zeros(len(pairs), N_NODES)
        for k, (i, j) in enumerate(pairs):
            A[k, i] = 1.0
            if j < N_NODES: A[k, j] = -1.0
        self.register_buffer("I", torch.tensor([p[0] for p in pairs])); self.register_buffer("J", torch.tensor([p[1] for p in pairs]))
        self.register_buffer("A", A)
        self.cond = nn.Sequential(nn.Linear(n_in + n_all, hidden), nn.Tanh(), nn.Linear(hidden, len(pairs)), nn.Sigmoid())
        self.physics = physics
        self.ploss = nn.Sequential(nn.Linear(n_in + n_all, hidden), nn.Tanh(), nn.Linear(hidden, N_NODES))
        self.log_kappa = nn.Parameter(torch.full((N_NODES,), -2.5))
        if physics:   # copper, hysteresis, eddy, magnet-eddy coefficients per node + gated residual
            self.c = nn.Parameter(torch.full((N_NODES, 4), -2.0))
            self.gate = nn.Parameter(torch.tensor(-3.0))

    def losses(self, z, phys, T):
        if not self.physics:
            return self.ploss(z).abs(), None
        # phys = [i_s^2, f*psi^2, f^2*psi^2, f^2*i_s^2] normalised with training maxima
        cu_fac = 1.0 + 0.393 * (T[:, 3:4] - 0.20)            # copper resistance vs winding temperature (alpha=0.00393/K)
        basis = torch.cat([phys[:, :1] * cu_fac.clamp(min=0.5), phys[:, 1:]], 1)     # [B,4]
        comp = basis.unsqueeze(1) * F.softplus(self.c).unsqueeze(0)                  # [B,nodes,4]
        resid = torch.sigmoid(self.gate) * F.softplus(self.ploss(z))                 # [B,nodes]
        return comp.sum(-1) + resid, torch.cat([comp, resid.unsqueeze(-1)], -1)

    def forward(self, x, phys, T, Tfix, dt):
        allT = torch.cat([T, Tfix], 1)
        z = torch.cat([x, allT], 1)
        g = self.cond(z)
        flow = (g * (allT[:, self.J] - allT[:, self.I])) @ self.A
        P, comp = self.losses(z, phys, T)
        Tn = T + dt * torch.pow(10.0, self.log_kappa) * (flow + P)
        return Tn.clamp(-1.0, 3.0), comp

class SeqModel:
    """Wrapper for kind in {'GRU','TNN','THERMA'}: chunked truncated BPTT over all training profiles in parallel."""
    seq = True
    def __init__(self, kind, seed):
        self.kind, self.seed = kind, seed
        self.aug = kind in ("THERMA-aug", "TNN-aug")                       # initial-state perturbation training (ablation)
        self.lam = LAM_RES if kind in ("THERMA", "THERMA-aug") else 0.0    # residual-loss penalty
        # small recurrent cells are launch-overhead bound on GPU: ~4-5x faster on CPU; the cuDNN GRU stays on GPU
        self.dev = DEV if kind == "GRU" else torch.device("cpu")

    def tensors(self, df, coolant_bias=0.0, init_offset=0.0):
        X, PH, Y, TF, L = [], [], [], [], []
        for p, g in df.groupby("profile_id", sort=True):
            x = self.sx(g[IN].values); X.append(x)
            PH.append(self.phys(g)); Y.append(g[TARGETS].values / 100.0)
            TF.append(g[["ambient", "coolant"]].values / 100.0); L.append(len(g))
        Tm = max(L); B = len(L)
        def pad(arrs, d):
            out = np.zeros((B, Tm, d), np.float32)
            for b, a in enumerate(arrs): out[b, :len(a)] = a
            return torch.tensor(out, device=self.dev)
        M = torch.zeros(B, Tm, device=self.dev)
        for b, n in enumerate(L): M[b, :n] = 1
        return pad(X, len(IN)), pad(PH, 4), pad(Y, 4), pad(TF, 2), M, L

    def phys(self, g):
        i2 = g["i_s2"].values / self.pmax["i_s2"]
        f = g["motor_speed"].values.clip(min=0) / self.pmax["motor_speed"]
        psi = np.clip((g["u_s"].values / self.pmax["u_s"]) / (f + 0.05), 0, 3) / 3
        return np.stack([i2, f * psi ** 2, f ** 2 * psi ** 2, f ** 2 * i2], 1)

    def build(self):
        if self.kind == "GRU":
            self.net = nn.ModuleDict(dict(h0=nn.Linear(4, 64), gru=nn.GRU(len(IN), 64, batch_first=True), out=nn.Linear(64, 4))).to(self.dev)
        else:
            self.net = TNNCell(len(IN), physics=self.kind.startswith("THERMA")).to(self.dev)

    def rollout(self, X, PH, TF, state, grad=True, keep_comp=False):
        """Run over a [B,L,...] chunk from `state`; returns predictions [B,L,4] and the final state."""
        T, outs, comps = state, [], []
        for k in range(X.shape[1]):
            T, comp = self.net(X[:, k], PH[:, k], T, TF[:, k], DT)
            outs.append(T)
            if keep_comp and comp is not None: comps.append(comp)
        return torch.stack(outs, 1), T, (torch.stack(comps, 1) if comps else None)

    def init_state(self, Y, offset=0.0):
        T0 = Y[:, 0] + offset / 100.0
        if self.kind == "GRU": return torch.tanh(self.net["h0"](T0)).unsqueeze(0).contiguous()
        return T0

    def run(self, X, PH, TF, Y, offset=0.0, keep_comp=False):
        with torch.no_grad():
            s = self.init_state(Y, offset); preds, comps = [], []
            for c in range(0, X.shape[1], 2048):
                sl = slice(c, c + 2048)
                if self.kind == "GRU":
                    h, s = self.net["gru"](X[:, sl], s); preds.append(self.net["out"](h))
                else:
                    p, s, comp = self.rollout(X[:, sl], PH[:, sl], TF[:, sl], s, keep_comp=keep_comp)
                    preds.append(p); comps.append(comp)
            P = torch.cat(preds, 1)
            return P, (torch.cat(comps, 1) if keep_comp and comps[0] is not None else None)

    def fit(self, dtr, dva):
        set_seed(self.seed)
        self.sx = Scaler().fit(dtr[IN].values)
        self.pmax = {c: float(np.abs(dtr[c]).max()) + 1e-6 for c in ["i_s2", "motor_speed", "u_s"]}
        self.build()
        opt = torch.optim.Adam(self.net.parameters(), 1e-3 if self.kind != "GRU" else 2e-3)
        sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=3)
        X, PH, Y, TF, M, _ = self.tensors(dtr); Xv, PHv, Yv, TFv, Mv, _ = self.tensors(dva)
        best, bstate, bad = 1e9, None, 0
        self.curve = []
        for ep in range(CFG["epochs_seq"]):
            noise = (torch.randn_like(Y[:, 0]) * 0.05) if self.aug else 0.0   # ~5 K initial-state perturbation
            s = self.init_state(Y) if self.kind == "GRU" else Y[:, 0] + noise
            if self.kind == "GRU": s = torch.tanh(self.net["h0"](Y[:, 0] + noise)).unsqueeze(0).contiguous()
            tl, n = 0.0, 0
            for c in range(0, X.shape[1], CFG["chunk"]):
                sl = slice(c, c + CFG["chunk"]); m = M[:, sl]
                if m.sum() == 0: break
                if self.kind == "GRU":
                    h, s_new = self.net["gru"](X[:, sl], s); p = self.net["out"](h)
                else:
                    p, s_new, comp = self.rollout(X[:, sl], PH[:, sl], TF[:, sl], s, keep_comp=self.lam > 0)
                loss = (((p - Y[:, sl]) ** 2).mean(-1) * m).sum() / m.sum()
                if self.lam > 0: loss = loss + self.lam * (comp[..., -1].mean(-1) * m).sum() / m.sum()
                opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(self.net.parameters(), 1.0); opt.step()
                s = s_new.detach(); tl += loss.item(); n += 1
            Pv, _ = self.run(Xv, PHv, TFv, Yv)
            v = ((((Pv - Yv) ** 2).mean(-1) * Mv).sum() / Mv.sum()).item()
            self.curve.append((ep, tl / max(n, 1), v)); sched.step(v)
            if v < best: best, bad, bstate = v, 0, {k: x.detach().clone() for k, x in self.net.state_dict().items()}
            else:
                bad += 1
                if bad >= CFG["patience"]: break
        self.net.load_state_dict(bstate)
        if self.kind == "THERMA": self.fit_sigma(dtr)
        return self

    def predict_df(self, df, init_offset=0.0, keep_comp=False):
        X, PH, Y, TF, M, L = self.tensors(df)
        P, comp = self.run(X, PH, TF, Y, offset=init_offset, keep_comp=keep_comp)
        P = P.cpu().numpy() * 100.0
        out = np.concatenate([P[b, :n] for b, n in enumerate(L)], 0)
        if keep_comp: return out, (comp.cpu().numpy() if comp is not None else None), L
        return out

    # --- heteroscedastic sigma head (THERMA only), trained on frozen roll-outs of the training profiles
    def sig_in(self, df, mu):
        return np.concatenate([self.sx(df[IN].values), mu / 100.0, np.concatenate([self.phys(g) for _, g in df.groupby("profile_id", sort=True)], 0)], 1)

    def fit_sigma(self, dtr):
        mu = self.predict_df(dtr); Z = torch.tensor(self.sig_in(dtr, mu), dtype=torch.float32)
        R = torch.tensor((dtr[TARGETS].values - mu) / 100.0, dtype=torch.float32)
        self.sig = nn.Sequential(nn.Linear(Z.shape[1], 32), nn.Tanh(), nn.Linear(32, 4)).to(self.dev)
        opt = torch.optim.Adam(self.sig.parameters(), 1e-3)
        for ep in range(CFG["sigma_epochs"]):
            for idx in torch.randperm(len(Z)).split(4096):
                ls = self.sig(Z[idx].to(self.dev)); r = R[idx].to(self.dev)
                loss = (ls + 0.5 * (r ** 2) * torch.exp(-2 * ls)).mean()    # Gaussian NLL in log-sigma form
                opt.zero_grad(); loss.backward(); opt.step()

    def residual_share(self, df):
        _, comp, L = self.predict_df(df, keep_comp=True)
        c = np.concatenate([comp[b, :n] for b, n in enumerate(L)], 0)     # drop padding
        return float(c[..., -1].sum() / max(c.sum(), 1e-12))

    def sigma(self, df, mu):
        with torch.no_grad():
            return torch.exp(self.sig(torch.tensor(self.sig_in(df, mu), dtype=torch.float32, device=self.dev))).cpu().numpy() * 100.0

    def n_params(self): return int(sum(p.numel() for p in self.net.parameters()))

# %% [markdown]
# ## 5. Metrics, conformal intervals, perturbations

# %%
def metrics(y, p):
    e = p - y
    out = {}
    for k, t in enumerate(TARGETS):
        out[f"MSE_{t}"] = float(np.mean(e[:, k] ** 2)); out[f"MAE_{t}"] = float(np.mean(np.abs(e[:, k])))
        out[f"MAX_{t}"] = float(np.max(np.abs(e[:, k])))
        out[f"R2_{t}"] = float(1 - np.sum(e[:, k] ** 2) / np.sum((y[:, k] - y[:, k].mean()) ** 2))
    out["MSE_mean"] = float(np.mean(e ** 2)); out["MAE_mean"] = float(np.mean(np.abs(e))); out["MAX_all"] = float(np.max(np.abs(e)))
    return out

def cq(scores, alpha=ALPHA):
    n = len(scores); return np.quantile(scores, min(1.0, np.ceil((n + 1) * (1 - alpha)) / n), axis=0, method="higher")

def interval_metrics(y, lo, hi, alpha=ALPHA):
    cov = ((y >= lo) & (y <= hi)).mean(0); w = (hi - lo).mean(0)
    wink = (hi - lo) + (2 / alpha) * (lo - y) * (y < lo) + (2 / alpha) * (y - hi) * (y > hi)
    return {**{f"PICP_{t}": float(cov[k]) for k, t in enumerate(TARGETS)}, **{f"MPIW_{t}": float(w[k]) for k, t in enumerate(TARGETS)},
            "PICP_mean": float(cov.mean()), "MPIW_mean": float(w.mean()), "Winkler_mean": float(wink.mean())}

def perturb(df, coolant_bias=0.0, current_noise=0.0, seed=0):
    d = df.copy()
    if coolant_bias: d["coolant"] = d["coolant"] + coolant_bias
    if current_noise:
        rng = np.random.default_rng(seed)
        for c in ["i_d", "i_q"]: d[c] = d[c] * (1 + current_noise * rng.standard_normal(len(d)))
    return add_feats(d[[c for c in df.columns if c not in ["i_s", "u_s", "P_el", "i_s2", "w_is"]]])

def per_profile_mse(df, pred):
    e2 = ((pred - df[TARGETS].values) ** 2).mean(1)
    return pd.Series(e2, index=df.index).groupby(df["profile_id"].values).mean()

# %% [markdown]
# ## 6. Experiment runner (results are cached per run, so a disconnect can resume)

# %%
STATIC = ["Ridge", "LightGBM", "MLP"]; SEQ = ["GRU", "TNN", "THERMA"]
ABL = ["TNN-aug", "THERMA-aug", "THERMA-lam0"]     # ablations (L1 only)
ALL_MODELS = STATIC + SEQ + ABL

def latency_ms(model):
    torch.set_num_threads(1)
    if not model.seq:
        x = np.random.randn(1, len(IN) * (1 + len(SPANS)))
        t0 = time.perf_counter(); [model.predict(x) for _ in range(200)]; return (time.perf_counter() - t0) / 200 * 1e3
    net = model.net.cpu()   # latency is measured on one CPU thread for every model
    with torch.no_grad():
        if model.kind == "GRU":
            x = torch.randn(1, 1, len(IN)); h = torch.zeros(1, 1, 64)
            t0 = time.perf_counter()
            for _ in range(1000): _, h = net["gru"](x, h); net["out"](h[0])
        else:
            x, ph, T, tf = torch.randn(1, len(IN)), torch.rand(1, 4), torch.full((1, 4), 0.5), torch.full((1, 2), 0.3)
            t0 = time.perf_counter()
            for _ in range(1000): T, _ = net(x, ph, T, tf, DT)
    model.net.to(model.dev); torch.set_num_threads(os.cpu_count())
    return (time.perf_counter() - t0) / 1000 * 1e3

def run_one(level, seed, fold, sp, name):
    key = f"{level}_s{seed}_f{fold}_{name}"; path = os.path.join(OUT, "runs", key + ".json")
    if os.path.exists(path): return json.load(open(path))
    t0 = time.time(); rec = dict(level=level, seed=seed, fold=fold, model=name)
    dtr, dva, dca, dte = (DATA[DATA.profile_id.isin(sp[k])] for k in ["train", "val", "cal", "test"])
    if name in STATIC:
        E = EW_CAUSAL
        m = StaticModel(name, seed).fit(E.loc[dtr.index].values, dtr[TARGETS].values, E.loc[dva.index].values, dva[TARGETS].values)
        pred_fn = lambda d: m.predict(ewma(d).values)
    else:
        m = SeqModel(name, seed).fit(dtr, dva); pred_fn = m.predict_df
        rec["curve"] = m.curve
        if name.startswith("THERMA"): rec["residual_share"] = m.residual_share(dte)
    yte = dte[TARGETS].values; pte = pred_fn(dte); pca = pred_fn(dca)
    rec.update(metrics(yte, pte))
    rec["per_profile"] = {int(k): float(v) for k, v in per_profile_mse(dte, pte).items()}
    # constant-width split-conformal intervals (all models)
    q = cq(np.abs(dca[TARGETS].values - pca))
    rec.update({f"const_{k}": v for k, v in interval_metrics(yte, pte - q, pte + q).items()})
    if name == "THERMA":     # adaptive (normalised) conformal intervals
        s_ca, s_te = m.sigma(dca, pca), m.sigma(dte, pte)
        qs = cq(np.abs(dca[TARGETS].values - pca) / s_ca)
        rec.update({f"adapt_{k}": v for k, v in interval_metrics(yte, pte - qs * s_te, pte + qs * s_te).items()})
        if level == "L1" and seed == CFG["seeds"][0]:
            p0 = dte.profile_id.unique()[0]; d0 = dte[dte.profile_id == p0]
            mu0, comp, _ = m.predict_df(d0, keep_comp=True); s0 = m.sigma(d0, mu0)
            np.savez(os.path.join(OUT, "runs", f"trace_{key}.npz"), y=d0[TARGETS].values, mu=mu0, lo=mu0 - qs * s0, hi=mu0 + qs * s0,
                     comp=comp, pid=p0, dt=DT)
    if level == "L1":       # stress tests
        stress = {}
        for tag, kw in [("coolant+3K", dict(coolant_bias=3.0)), ("current_noise5%", dict(current_noise=0.05, seed=seed))]:
            dp = perturb(dte, **kw); stress[tag] = metrics(yte, pred_fn(dp))["MSE_mean"]
        if name in SEQ + ABL:
            for off in (+10.0, -10.0): stress[f"init{off:+.0f}K"] = metrics(yte, m.predict_df(dte, init_offset=off))["MSE_mean"]
        rec["stress"] = stress
        rec["n_params"] = m.n_params(); rec["latency_ms_cpu"] = latency_ms(m)
        if name in SEQ + ABL and seed == CFG["seeds"][0]:
            np.save(os.path.join(OUT, "runs", f"pred_{key}.npy"), pte)
    rec["seconds"] = time.time() - t0
    json.dump(rec, open(path, "w")); print(f"{key}: MSE={rec['MSE_mean']:.2f} K^2  ({rec['seconds']:.0f}s)")
    return rec

def run_L0(seed):
    """Leaky protocol: random row split over all profiles (same causal EWMA features as L1/L2; only the split differs)."""
    out = []
    rng = np.random.default_rng(seed); idx = rng.permutation(len(DATA)); n = len(idx)
    tr, va, te = idx[: int(.7 * n)], idx[int(.7 * n): int(.8 * n)], idx[int(.8 * n):]
    E = EW_CAUSAL.values; Y = DATA[TARGETS].values
    for name in STATIC:
        key = f"L0_s{seed}_f0_{name}"; path = os.path.join(OUT, "runs", key + ".json")
        if os.path.exists(path): out.append(json.load(open(path))); continue
        m = StaticModel(name, seed).fit(E[tr], Y[tr], E[va], Y[va])
        rec = dict(level="L0", seed=seed, fold=0, model=name, **metrics(Y[te], m.predict(E[te])))
        te_c = te[np.isin(DATA.profile_id.values[te], CANON_TEST)]
        if len(te_c): rec["MSE_mean_testprofiles"] = metrics(Y[te_c], m.predict(E[te_c]))["MSE_mean"]
        json.dump(rec, open(path, "w")); print(f"{key}: MSE={rec['MSE_mean']:.2f}"); out.append(rec)
    return out

RESULTS = []
if "L0" in CFG["levels"]:
    for s in CFG["seeds"]: RESULTS += run_L0(s)
if "L1" in CFG["levels"]:
    for s in CFG["seeds"]:
        for f, sp in splits("L1", s):
            print("L1 split:", {k: (v if k != "train" else f"{len(v)} profiles") for k, v in sp.items()})
            for name in STATIC + SEQ + (ABL if s == CFG["seeds"][0] else []): RESULTS.append(run_one("L1", s, f, sp, name))
if "L2" in CFG["levels"]:
    for s in CFG["seeds_L2"]:
        for f, sp in splits("L2", s):
            for name in STATIC + SEQ: RESULTS.append(run_one("L2", s, f, sp, name))

# %% [markdown]
# ## 7. Tables

# %%
R = pd.DataFrame([{k: v for k, v in r.items() if not isinstance(v, (dict, list))} for r in RESULTS])
pd.set_option("display.width", 200); pd.set_option("display.max_columns", 40)

def mean_sd(df, cols):
    g = df.groupby("model")[cols]
    t = g.mean().round(3).astype(str) + " ± " + g.std().fillna(0).round(3).astype(str)
    return t.reindex([m for m in ALL_MODELS if m in t.index])

# Table A: leakage ladder (same static models under L0 vs L1 [vs L2])
lad = R[R.model.isin(STATIC)].groupby(["model", "level"])["MSE_mean"].mean().unstack().reindex(STATIC)
if "MSE_mean_testprofiles" in R:
    lad.insert(1, "L0_on_test_profiles", R[(R.level == "L0") & R.model.isin(STATIC)].groupby("model")["MSE_mean_testprofiles"].mean().reindex(STATIC))
if "L0_on_test_profiles" in lad and "L1" in lad: lad["inflation_L1/L0"] = (lad["L1"] / lad["L0_on_test_profiles"]).round(1)
lad.to_csv(os.path.join(OUT, "table_leakage_ladder.csv")); print("\nLEAKAGE LADDER (MSE, K^2)\n", lad.round(3))

cols = [f"MSE_{t}" for t in TARGETS] + ["MSE_mean", "MAE_mean", "MAX_all"]
for lvl in ["L1", "L2"]:
    sub = R[R.level == lvl]
    if len(sub):
        t = mean_sd(sub, cols + [f"R2_{t}" for t in TARGETS]); t.to_csv(os.path.join(OUT, f"table_main_{lvl}.csv"))
        print(f"\nMAIN RESULTS {lvl} (mean ± sd over {'seeds' if lvl=='L1' else 'folds'})\n", t[cols])

# Table: intervals
iv = []
for r in RESULTS:
    if r["level"] in ("L1", "L2") and "const_PICP_mean" in r:
        iv.append(dict(level=r["level"], model=r["model"], method="constant", PICP=r["const_PICP_mean"], MPIW=r["const_MPIW_mean"], Winkler=r["const_Winkler_mean"]))
        if "adapt_PICP_mean" in r:
            iv.append(dict(level=r["level"], model=r["model"], method="adaptive (sigma)", PICP=r["adapt_PICP_mean"], MPIW=r["adapt_MPIW_mean"], Winkler=r["adapt_Winkler_mean"]))
IV = pd.DataFrame(iv).groupby(["level", "model", "method"]).mean().round(3); IV.to_csv(os.path.join(OUT, "table_intervals.csv"))
print(f"\n{int((1-ALPHA)*100)}% INTERVALS (target coverage {1-ALPHA:.2f})\n", IV)

# Table: stress + cost (L1)
st = pd.DataFrame([dict(model=r["model"], seed=r["seed"], clean=r["MSE_mean"], **r["stress"], params=r["n_params"], latency_ms=r["latency_ms_cpu"])
                   for r in RESULTS if r["level"] == "L1"]).groupby("model").mean(numeric_only=True).drop(columns="seed").reindex(ALL_MODELS)
st.to_csv(os.path.join(OUT, "table_stress_cost.csv")); print("\nSTRESS TESTS (MSE, K^2) AND COST\n", st.round(3))

# Ablation table (L1)
abl = R[(R.level == "L1") & R.model.isin(["TNN", "TNN-aug", "THERMA-lam0", "THERMA-aug", "THERMA"])]
if len(abl):
    A = abl.groupby("model")[["MSE_mean", "MAX_all"] + (["residual_share"] if "residual_share" in abl else [])].agg(["mean", "std"]).round(3)
    A.to_csv(os.path.join(OUT, "table_ablation_L1.csv")); print("\nABLATION (L1)\n", A)

# Statistics: per-profile MSE, out-of-fold (L2), THERMA vs each model, Wilcoxon + Holm
L2r = [r for r in RESULTS if r["level"] == "L2"]
if L2r:
    pp = {}
    for r in L2r: pp.setdefault(r["model"], {}).update(r["per_profile"])
    PP = pd.DataFrame(pp); PP.to_csv(os.path.join(OUT, "per_profile_mse_L2.csv"))
    rows = []
    for mname in [m for m in ALL_MODELS if m != "THERMA" and m in PP]:
        d = PP[["THERMA", mname]].dropna(); st_, p = wilcoxon(d["THERMA"], d[mname])
        rows.append(dict(vs=mname, n_profiles=len(d), median_THERMA=d["THERMA"].median(), median_other=d[mname].median(),
                         THERMA_better_in=int((d["THERMA"] < d[mname]).sum()), p_raw=p))
    S = pd.DataFrame(rows).sort_values("p_raw"); k = len(S)
    S["p_holm"] = np.minimum(1, np.maximum.accumulate([(k - i) * p for i, p in enumerate(S.p_raw)]))
    S.to_csv(os.path.join(OUT, "table_stats_L2.csv")); print("\nWILCOXON (per-profile MSE, L2 out-of-fold)\n", S.round(4))
else:
    print("\n(Statistical tests need L2: run MODE='FULL'.)")

# %% [markdown]
# ## 8. Figures

# %%
FIG = os.path.join(OUT, "figs")
plt.rcParams.update({"font.family": "serif", "font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
COL = {"Ridge": "#9aa0a6", "LightGBM": "#7f8c8d", "MLP": "#b0b7bf", "GRU": "#4c72b0", "TNN": "#55a868", "THERMA": "#c44e52",
       "TNN-aug": "#8fd19e", "THERMA-aug": "#e5989b", "THERMA-lam0": "#9d4edd"}

# Fig 1: leakage ladder
if "L0" in lad:
    fig, ax = plt.subplots(figsize=(3.5, 2.4)); lv = [c for c in ["L0_on_test_profiles", "L1", "L2"] if c in lad]
    w = 0.8 / len(lv)
    for i, l in enumerate(lv): ax.bar(np.arange(len(STATIC)) + i * w, lad[l], w, label={"L0_on_test_profiles": "L0 random rows (leaky)", "L1": "L1 profile hold-out", "L2": "L2 grouped k-fold"}[l])
    ax.set_xticks(np.arange(len(STATIC)) + w * (len(lv) - 1) / 2, STATIC); ax.set_ylabel("Test MSE (K$^2$)"); ax.set_yscale("log"); ax.legend(frameon=False, fontsize=7)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig1_leakage_ladder.png"), dpi=300); plt.show()

# Fig 2: THERMA trace with adaptive conformal interval
tr = glob.glob(os.path.join(OUT, "runs", "trace_*THERMA.npz"))
if tr:
    z = np.load(tr[0], allow_pickle=True); tt = np.arange(len(z["y"])) * float(z["dt"]) / 60
    fig, axs = plt.subplots(2, 2, figsize=(7.1, 4.0), sharex=True)
    for k, ax in enumerate(axs.flat):
        ax.fill_between(tt, z["lo"][:, k], z["hi"][:, k], color=COL["THERMA"], alpha=0.2, lw=0, label=f"{int((1-ALPHA)*100)}% conformal interval")
        ax.plot(tt, z["y"][:, k], "k", lw=0.8, label="measured"); ax.plot(tt, z["mu"][:, k], color=COL["THERMA"], lw=0.8, label="THERMA-Net")
        ax.set_title(TARGETS[k].replace("_", " "), fontsize=9); ax.set_ylabel("Temperature (°C)")
    for ax in axs[1]: ax.set_xlabel("Time (min)")
    axs[0, 0].legend(frameon=False, fontsize=7); fig.suptitle(f"Test profile {int(z['pid'])}", fontsize=9)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig2_trace_intervals.png"), dpi=300); plt.show()

    # Fig 5: loss attribution (THERMA physics-structured losses, permanent magnet and winding nodes)
    if z["comp"].ndim == 4:
        comp = z["comp"][0]; names = ["copper", "hysteresis", "eddy", "magnet eddy", "residual"]
        fig, axs = plt.subplots(1, 2, figsize=(7.1, 2.3), sharex=True)
        for ax, node in zip(axs, [0, 3]):
            ax.stackplot(tt, comp[: len(tt), node, :].T, labels=names, alpha=0.85); ax.set_title(f"{TARGETS[node]} node", fontsize=9)
            ax.set_xlabel("Time (min)"); ax.set_ylabel("Learned loss term (a.u.)")
        axs[1].legend(frameon=False, fontsize=7, loc="upper right"); fig.tight_layout()
        fig.savefig(os.path.join(FIG, "fig5_loss_attribution.png"), dpi=300); plt.show()

# Fig 3: per-profile MSE distribution (L2) or per-target MSE (L1)
if L2r:
    fig, ax = plt.subplots(figsize=(3.5, 2.4)); order = [m for m in ALL_MODELS if m in PP]
    ax.boxplot([PP[m].dropna() for m in order], showfliers=False); ax.set_xticks(range(1, len(order) + 1), order); ax.set_yscale("log"); ax.set_ylabel("Per-profile MSE (K$^2$)")
    plt.xticks(rotation=30); fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig3_per_profile_L2.png"), dpi=300); plt.show()
else:
    sub = R[R.level == "L1"].groupby("model")[[f"MSE_{t}" for t in TARGETS]].mean().reindex(ALL_MODELS)
    ax = sub.plot.bar(figsize=(3.5, 2.4), width=0.8); ax.set_ylabel("Test MSE (K$^2$)"); ax.legend([t.replace("_", " ") for t in TARGETS], frameon=False, fontsize=7)
    plt.tight_layout(); plt.savefig(os.path.join(FIG, "fig3_per_target_L1.png"), dpi=300); plt.show()

# Fig 4: stress tests
sc = [c for c in ["clean", "init+10K", "init-10K", "coolant+3K", "current_noise5%"] if c in st]
ax = st.loc[[m for m in SEQ], sc].T.plot.bar(figsize=(3.5, 2.4), color=[COL[m] for m in SEQ], width=0.8)
ax.set_ylabel("Test MSE (K$^2$)"); ax.legend(frameon=False, fontsize=7); plt.xticks(rotation=25); plt.tight_layout()
plt.savefig(os.path.join(FIG, "fig4_stress.png"), dpi=300); plt.show()

# Fig 6: accuracy vs model size
fig, ax = plt.subplots(figsize=(3.5, 2.4))
for m in ALL_MODELS:
    if m in st.index and not np.isnan(st.loc[m, "params"]): ax.scatter(st.loc[m, "params"], st.loc[m, "clean"], color=COL[m], s=25); ax.annotate(m, (st.loc[m, "params"], st.loc[m, "clean"]), fontsize=7, xytext=(3, 3), textcoords="offset points")
ax.set_xscale("log"); ax.set_xlabel("Model parameters"); ax.set_ylabel("Test MSE (K$^2$), L1"); fig.tight_layout()
fig.savefig(os.path.join(FIG, "fig6_accuracy_vs_size.png"), dpi=300); plt.show()

# %% [markdown]
# ## 9. Save manifest and zip everything

# %%
manifest = dict(mode=MODE, cfg=CFG, alpha=ALPHA, dt=DT, n_rows=len(DATA), n_profiles=len(PIDS), csv=os.path.basename(CSV),
                python=platform.python_version(), torch=torch.__version__, lightgbm=lgb.__version__, device=str(DEV),
                canonical_test=CANON_TEST, canonical_val=CANON_VAL, spans=SPANS)
json.dump(manifest, open(os.path.join(OUT, "manifest.json"), "w"), indent=1)
zp = os.path.join(BASE, f"PMSM_THERMA_v3_{MODE}_results.zip")
with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED) as zf:
    for f in glob.glob(os.path.join(OUT, "**", "*"), recursive=True):
        if os.path.isfile(f) and not f.endswith(".npy"): zf.write(f, os.path.relpath(f, BASE))
print("saved:", zp)
if IN_COLAB:
    from google.colab import files; files.download(zp)
