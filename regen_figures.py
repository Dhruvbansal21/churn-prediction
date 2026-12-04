"""Regenerate Fig. 7 (segment order) and Fig. 10 (local SHAP, labels outside bars) without re-running Phase 1 steps.
Refits the frozen-spec CatBoost pipeline on dev (same seed/hyper-parameters as step7/final_dev.py) and checks that the
explained customers and top-5 SHAP values match step7/local_explanations.json."""
import sys, json, shutil, pathlib
S = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(S / "src"))
import numpy as np, pandas as pd, warnings, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt; warnings.filterwarnings("ignore")
import shap
from features1 import *
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.feature_selection import VarianceThreshold
from catboost import CatBoostClassifier
plt.rcParams.update({"savefig.dpi": 300, "font.size": 8})
DESTS = [S / "step7/figures", S / "final/figures", S / "paper/figures"]
def save(fig, name):
    for d in DESTS:
        fig.savefig(d / name, bbox_inches="tight")
    plt.close(fig)

# ---- Fig. 7: ascending dev churn order (matches Table III / Fig. 3)
ORDER = ["High-Value Customer", "Recent Active Buyer", "Lapsing Regular", "Inactive / At-Risk"]
g = pd.read_csv(S / "step7/segment_profiles_dev.csv").set_index("Segment").loc[ORDER]
cell = pd.read_csv(S / "step7/recommendation_cells_dev.csv")
pv = cell.pivot(index="Segment", columns="Risk_Level", values="n")[["LOW", "MEDIUM", "HIGH"]].reindex(ORDER).fillna(0)
assert list(g.Churn_rate.values) == sorted(g.Churn_rate.values)
fig, ax = plt.subplots(1, 2, figsize=(10, 3.4))
ax[0].bar(g.index, g.Churn_rate * 100, color="#1f77b4"); ax[0].set(title="Dev churn rate by segment (%)", ylabel="%"); ax[0].tick_params(axis="x", rotation=15)
pv.plot.bar(stacked=True, ax=ax[1], color=["#9ecae1", "#fdae6b", "#d62728"]); ax[1].set(title="Customers by segment x risk (dev OOF)", xlabel=""); ax[1].tick_params(axis="x", rotation=15)
plt.tight_layout(); save(fig, "fig_segments_risk_distribution.png")
shutil.copy(S / "paper/figures/fig_segments_risk_distribution.png", S / "paper/figures/fig_recommendation_distribution.png")
shutil.copy(S / "paper/figures/fig_segments_risk_distribution.png", S / "final/figures/fig_recommendation_distribution.png")

# ---- Fig. 10: local SHAP, own waterfall so value labels never sit inside narrow bars
c = pd.read_pickle(S / "step4/features_iter1.pkl"); d = c[c.split == "dev"].reset_index(drop=True); y = d["Churn"].values
F = LEGACY_FEATURES + GROUPS["A_cadence"] + GROUPS["C_volatility"] + GROUPS["E_returns"]; X = d[F]
hp = json.load(open(S / "step6/final_hyperparameters_fulldev.json"))["CatBoost"]["params"]; hp = {k.replace("m__", ""): v for k, v in hp.items()}
mf = Pipeline([("imp", SimpleImputer(strategy="median", add_indicator=True)), ("vt", VarianceThreshold(1e-8)),
               ("m", CatBoostClassifier(random_seed=SEED, verbose=0, thread_count=2, **hp))]).fit(X, y)
Z = mf[:-1].transform(X); names = [n.replace("missingindicator_", "miss_") for n in mf[:-1].get_feature_names_out(F)]
print("model inputs:", len(names), "base features:", len(F), "missing indicators:", sum(n.startswith("miss_") for n in names))
ex = shap.TreeExplainer(mf[-1]); sv = ex.shap_values(Z); base = float(np.ravel(ex.expected_value)[0])
oof = pd.read_csv(S / "step7/final_oof_dev.csv").p_final_oof.values
hi = int(np.argmin(np.abs(oof - 0.90) + (y == 0) * 10)); lo = int(np.argmin(np.abs(oof - 0.10) + (y == 1) * 10))
ref = json.load(open(S / "step7/local_explanations.json"))
def wf(i, lab, K=9):
    v = sv[i]; idx = np.argsort(-np.abs(v))[:K]; other = v.sum() - v[idx].sum(); n_other = len(v) - K
    rows = [(f"{Z[i][j]:.3g} = {names[j]}", v[j]) for j in idx] + [(f"{n_other} other features", other)]
    fig, ax = plt.subplots(figsize=(5.4, 3.7)); cum = base; xs = [base]
    for k, (lbl, val) in enumerate(rows):
        yk = len(rows) - 1 - k
        ax.barh(yk, val, left=cum, color="#ff0051" if val > 0 else "#008bfb", height=0.7)
        ax.text(cum + val + (0.04 if val > 0 else -0.04), yk, f"{val:+.2f}", va="center", ha="left" if val > 0 else "right", fontsize=7, color="#ff0051" if val > 0 else "#008bfb")
        cum += val; xs += [cum]
    ax.set_yticks(range(len(rows))); ax.set_yticklabels([r[0] for r in rows][::-1], fontsize=7)
    lo_, hi_ = min(xs), max(xs); pad = 0.18 * (hi_ - lo_); ax.set_xlim(lo_ - pad, hi_ + pad)
    ax.axvline(base, color="grey", lw=0.6, ls="--"); ax.axvline(cum, color="grey", lw=0.6, ls="--")
    ax.set_xlabel(f"log-odds of churn   (E[f(X)] = {base:.2f}, f(x) = {cum:.2f})", fontsize=7)
    ax.set_title(f"Local explanation: {lab}-risk customer (OOF p={oof[i]:.2f}, churn={y[i]})", fontsize=8)
    for s_ in ("top", "right"): ax.spines[s_].set_visible(False)
    plt.tight_layout(); save(fig, f"fig_shap_local_{lab}.png")
for lab, i in (("high", hi), ("low", lo)):
    assert str(d["Customer ID"].iloc[i]) == ref[lab]["customer_id"], (lab, "customer mismatch")
    top = pd.Series(sv[i], index=names).abs().sort_values(ascending=False).head(5).index
    assert all(abs(sv[i][names.index(k)] - ref[lab]["top5_shap"][k]) < 1e-3 for k in top), (lab, "SHAP mismatch")
    wf(i, lab)
print("figures regenerated; local explanations match step7/local_explanations.json")
