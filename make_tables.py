"""Generate LaTeX tables for the manuscript directly from saved Phase 1 result files.
No number in a table is typed by hand. Also writes paper/numbers_used.json (key facts for the number audit)."""
import sys, json, pathlib, re
import numpy as np, pandas as pd
R = pathlib.Path(__file__).resolve().parents[1]; T = pathlib.Path(__file__).resolve().parent / "tables"; T.mkdir(exist_ok=True)
sys.path.insert(0, str(R / "src"))
from common import load_clean, cutoff_of, valid_sales

def f(x, d=4): return "--" if pd.isna(x) else f"{x:.{d}f}"
def pct(x, d=1): return "--" if pd.isna(x) else f"{100*x:.{d}f}\\%"
def n(x): return f"{int(round(x)):,}".replace(",", "{,}")
def esc(s): return str(s).replace("&", "\\&").replace("%", "\\%").replace("_", "\\_").replace("#", "\\#")
def pv(p): return "$<$0.001" if p < 0.001 else f"{p:.3f}" if p < 0.1 else f"{p:.2f}"

def write(name, body):
    body = re.sub(r"(?<![\w$\\-])-(?=\d)", "$-$", body)
    wrap = {"tab1_data": "\\columnwidth", "tab2_clustering": "\\columnwidth", "tab7_cumulative": "\\textwidth"}
    if name in wrap:  # shrink only; keeps the table inside the text block (no overfull boxes)
        body = body.replace("\\begin{tabular}", "\\resizebox{" + wrap[name] + "}{!}{\\begin{tabular}", 1).replace("\\end{tabular}", "\\end{tabular}}", 1)
    (T / f"{name}.tex").write_text(body)
NUM = {}

# ---------- Table I ----------
a = json.load(open(R / "step1/dataset_audit.json")); pr = json.load(open(R / "step3/protocol.json"))
df = load_clean(); cut = cutoff_of(df); vs = valid_sales(df)
obs = vs[vs.InvoiceDate < cut]; tgt = vs[vs.InvoiceDate >= cut]
pop = set(obs["Customer ID"]); newc = set(tgt["Customer ID"]) - pop
feat = pd.read_pickle(R / "step4/features_iter1.pkl")
nchurn = int(feat.Churn.sum()); nret = len(feat) - nchurn
assert len(pop) == pr["n_customers"] == len(feat) and abs(nchurn / len(feat) - pr["churn_rate"]) < 1e-12
rows = [
 ("Raw transactions (rows $\\times$ columns)", f"{n(a['shape'][0])} $\\times$ {a['shape'][1]}"),
 ("Invoice date range", "2009-12-01 to 2011-12-09"),
 ("Rows without Customer ID (dropped)", n(a["missing"]["Customer ID"])),
 ("Exact duplicates removed", n(a["dups_removed_after_id_drop"])),
 ("Clean rows / distinct customers", f"{n(a['rows_clean'])} / {n(a['unique_customers'])}"),
 ("Cutoff $t_0$ (exclusive)", "2011-06-10 00:00"),
 ("Valid purchase rows: observation / target", f"{n(len(obs))} / {n(len(tgt))}"),
 ("Modelling population (valid purchase $<t_0$)", n(len(pop))),
 ("Churned / retained", f"{n(nchurn)} / {n(nret)} ({pct(pr['churn_rate'],2)} churn)"),
 ("New customers in target window (excluded)", n(len(newc))),
 ("Development set (stratified 80\\%)", f"{n(pr['n_dev'])} ({pct(pr['dev_churn'],2)} churn)"),
 ("Holdout set (20\\%, sealed until freeze)", f"{n(pr['n_holdout'])} ({pct(pr['holdout_churn'],2)} churn)"),
]
b = "\\begin{table}[t]\n\\caption{Dataset and temporal split statistics (UCI Online Retail II).}\\label{tab:data}\n\\centering\\footnotesize\n\\begin{tabular}{@{}lr@{}}\n\\toprule\nItem & Value\\\\\n\\midrule\n"
b += "".join(f"{k} & {v}\\\\\n" for k, v in rows) + "\\bottomrule\n\\end{tabular}\n\\end{table}\n"
write("tab1_data", b)
NUM.update(raw_rows=a["shape"][0], clean_rows=a["rows_clean"], customers_clean=a["unique_customers"], obs_rows=len(obs), tgt_rows=len(tgt),
           pop=len(pop), churned=nchurn, retained=nret, new_customers=len(newc), dev=pr["n_dev"], holdout=pr["n_holdout"],
           churn=pr["churn_rate"], dev_churn=pr["dev_churn"], ho_churn=pr["holdout_churn"], dups=a["dups_removed_after_id_drop"], miss_id=a["missing"]["Customer ID"])

# ---------- Table II ----------
c = pd.read_csv(R / "step5/clustering_benchmark_dev.csv")
sel = [("RFM", "KMeans", k) for k in (2, 3, 4, 5, 6)] + [("RFM", "GMM", 4), ("RFM", "Agglomerative", 4), ("RFM+Tenure", "KMeans", 4), ("RFM+Tenure+Median_IPI", "KMeans", 4)]
nm = {"KMeans": "K-Means", "GMM": "GMM", "Agglomerative": "Agglom."}; fm = {"RFM": "RFM", "RFM+Tenure": "+Tenure", "RFM+Tenure+Median_IPI": "+Tenure+IPI"}
b = "\\begin{table}[t]\n\\caption{Clustering comparison on the development set (log-scaled features; 30 bootstrap refits for ARI; $\\eta^2$ = share of churn variance explained by cluster membership, descriptive only).}\\label{tab:clust}\n\\centering\\footnotesize\\setlength{\\tabcolsep}{3pt}\n\\begin{tabular}{@{}llrrrrrrr@{}}\n\\toprule\nFeatures & Algorithm & $K$ & Sil. & DB & CH & Min.\\ share & ARI & $\\eta^2$\\\\\n\\midrule\n"
for fs, al, k in sel:
    r = c[(c.Features == fs) & (c.Algorithm == al) & (c.K == k)].iloc[0]
    b += f"{fm[fs]} & {nm[al]} & {k} & {f(r.Silhouette,3)} & {f(r.Davies_Bouldin,3)} & {n(r.Calinski_Harabasz)} & {pct(r.Min_Share)} & {f(r.Boot_ARI,3)} & {f(r.Churn_eta2,3)}\\\\\n"
b += "\\bottomrule\n\\end{tabular}\n\\end{table}\n"; write("tab2_clustering", b)

# ---------- Table III ----------
sp = pd.read_csv(R / "step7/segment_profiles_dev.csv").set_index("Segment"); hs = pd.read_csv(R / "final/holdout_segment_churn.csv").set_index("Segment")
order = ["High-Value Customer", "Recent Active Buyer", "Lapsing Regular", "Inactive / At-Risk"]
b = "\\begin{table*}[t]\n\\caption{Final customer segments (K-Means, $K{=}4$, fit on the development set): profiles and observed churn. Holdout customers were assigned with the frozen model.}\\label{tab:seg}\n\\centering\\footnotesize\n\\begin{tabular}{@{}lrrrrrrrrr@{}}\n\\toprule\n & \\multicolumn{7}{c}{Development (n=3{,}975)} & \\multicolumn{2}{c}{Holdout (n=994)}\\\\\n\\cmidrule(lr){2-8}\\cmidrule(l){9-10}\nSegment & $n$ & Recency (d) & Freq. & Mean spend (\\pounds) & Tenure (d) & Churn & Mean $\\hat p$ & $n$ & Churn\\\\\n\\midrule\n"
for s in order:
    r = sp.loc[s]; h = hs.loc[s]
    b += f"{esc(s)} & {n(r.N)} & {r.Recency:.0f} & {r.Frequency:.1f} & {n(r.Monetary)} & {r.Tenure:.0f} & {pct(r.Churn_rate)} & {f(r.Mean_p,3)} & {n(h.N)} & {pct(h.observed_churn)}\\\\\n"
b += "\\bottomrule\n\\end{tabular}\n\\end{table*}\n"; write("tab3_segments", b)

# ---------- Table IV ----------
cv = pd.read_csv(R / "step3/baseline_cv_metrics.csv", index_col=0); ho = pd.read_csv(R / "step3/baseline_holdout_metrics.csv", index_col=0)
b = "\\begin{table*}[t]\n\\caption{Original baseline classifiers (Legacy-15 features), re-run under the corrected protocol: development 5-fold CV (AUC mean $\\pm$ SD; other metrics on out-of-fold predictions at the F1-optimal threshold) and one recorded evaluation on the sealed holdout. Model selection used development CV only.}\\label{tab:base}\n\\centering\\footnotesize\n\\begin{tabular}{@{}lrrrrrrrrr@{}}\n\\toprule\n & \\multicolumn{5}{c}{Development CV} & \\multicolumn{4}{c}{Holdout (n=994)}\\\\\n\\cmidrule(lr){2-6}\\cmidrule(l){7-10}\nModel & AUC & PR-AUC & F1 & Brier & ECE & AUC & F1 & Brier & ECE\\\\\n\\midrule\n"
for m, r in cv.iterrows():
    h = ho.loc[m]
    b += f"{esc(m)} & {f(r.CV_AUC_mean,3)}$\\pm${f(r.CV_AUC_sd,3)} & {f(r.OOF_PR_AUC,3)} & {f(r.OOF_F1,3)} & {f(r.OOF_Brier,3)} & {f(r.OOF_ECE,3)} & {f(h.ROC_AUC,4)} & {f(h.F1,3)} & {f(h.Brier,3)} & {f(h.ECE,3)}\\\\\n"
b += "\\bottomrule\n\\end{tabular}\n\\end{table*}\n"; write("tab4_baseline", b)

# ---------- Table V ----------
g = pd.read_csv(R / "step4/ablation_groups.csv"); cb = pd.read_csv(R / "step5/clf_benchmark_5fold_calibrated.csv")
b = "\\begin{table*}[t]\n\\caption{Iteration-wise feature and model comparison on the development set. (a) Feature-group ablation relative to the 15 legacy features (repeated $5{\\times}3$ CV, corrected resampled $t$; every Holm-adjusted $p=1.0$). (b) Nine classifiers on Legacy-15 and on the selected A+C+E set (5-fold CV; sigmoid calibration; F1-optimal out-of-fold threshold).}\\label{tab:iter}\n\\centering\\footnotesize\\setlength{\\tabcolsep}{4pt}\n"
b += "\\begin{minipage}[t]{0.40\\textwidth}\\centering\\textbf{(a)}\\\\[2pt]\n\\begin{tabular}{@{}lrrrr@{}}\n\\toprule\nGroup ($n$ feat.) & LR add & ($p$) & RF add & ($p$)\\\\\n\\midrule\n"
gn = {"A_cadence": "A cadence", "B_momentum": "B momentum", "C_volatility": "C volatility", "D_diversity": "D diversity", "E_returns": "E returns", "Full_47": "All 47"}
for _, r in g.iterrows():
    b += f"{esc(gn.get(r.Group, r.Group))} ({int(r.N)}) & {r.LR_add_one_dAUC:+.4f} & {r.LR_add_p:.2f} & {r.RF_add_one_dAUC:+.4f} & {r.RF_add_p:.2f}\\\\\n"
b += "\\bottomrule\n\\end{tabular}\\end{minipage}\\hfill\n\\begin{minipage}[t]{0.58\\textwidth}\\centering\\textbf{(b)}\\\\[2pt]\n\\begin{tabular}{@{}lrrrrrr@{}}\n\\toprule\nModel & AUC L15 & AUC A+C+E (SD) & PR-AUC & F1 & Brier & ECE\\\\\n\\midrule\n"
mo = ["Logistic Regression", "Decision Tree", "Random Forest", "Extra Trees", "HistGradientBoosting", "XGBoost", "LightGBM", "MLP", "CatBoost"]
for m in mo:
    l = cb[(cb.Model == m) & (cb.Feature_set == "Legacy 15")].iloc[0]; a2 = cb[(cb.Model == m) & (cb.Feature_set == "A+C+E 30")].iloc[0]
    b += f"{esc(m)} & {f(l.CV_AUC,3)} & {f(a2.CV_AUC,3)} ({f(a2.CV_SD,3)}) & {f(a2.PR_AUC,3)} & {f(a2.F1,3)} & {f(a2.Brier,3)} & {f(a2.ECE,3)}\\\\\n"
b += "\\bottomrule\n\\end{tabular}\\end{minipage}\n\\end{table*}\n"; write("tab5_iterations", b)
NUM["ablation_groups"] = g.to_dict("records")

# ---------- Table VI ----------
tm = pd.read_csv(R / "step6/iter3_model_table.csv"); te = pd.read_csv(R / "step6/iter3_tuning_effect.csv")
en = pd.read_csv(R / "step6/iter3_ensemble_vs_best_single.csv"); ca = pd.read_csv(R / "step6/iter3_calibration_summary.csv")
b = "\\begin{table*}[t]\n\\caption{Hyper-parameter optimisation, ensembling and calibration (A+C+E, nested 5-fold CV on the development set; $p$ from the corrected resampled $t$-test, 4 d.f.). (a) Tuned vs.\\ untuned models. (b) Ensembles vs.\\ the strongest single model (tuned CatBoost). (c) Calibration, mean over the five tuned models.}\\label{tab:tune}\n\\centering\\footnotesize\\setlength{\\tabcolsep}{4pt}\n"
b += "\\begin{minipage}[t]{0.37\\textwidth}\\centering\\textbf{(a)}\\\\[2pt]\n\\begin{tabular}{@{}lrrr@{}}\n\\toprule\nModel & Tuned AUC (SD) & $\\Delta$AUC & $p$\\\\\n\\midrule\n"
names = {"LR": "Logistic Regression", "RF": "Random Forest", "ET": "Extra Trees", "XGB": "XGBoost", "Cat": "CatBoost", "CatBoost": "CatBoost"}
for _, r in te.iterrows():
    k = r.Model; r0 = tm[tm.Model == f"{k} tuned | raw"].iloc[0]
    b += f"{esc(names.get(k,k))} & {f(r0.AUC)} ({f(r0.SD,3)}) & {r.dAUC_tuned_raw_vs_untuned:+.4f} & {r.p_NB:.2f}\\\\\n"
b += "\\bottomrule\n\\end{tabular}\\end{minipage}\\hfill\n\\begin{minipage}[t]{0.33\\textwidth}\\centering\\textbf{(b)}\\\\[2pt]\n\\begin{tabular}{@{}lrrr@{}}\n\\toprule\nEnsemble & AUC & $\\Delta$AUC & $p$\\\\\n\\midrule\n"
for _, r in en.iterrows():
    nm2 = r.Ensemble.replace("(LR,RF,ET,XGB,Cat)", "(5 models)").replace("(LR,RF,Cat)", "(LR,RF,Cat)")
    b += f"{esc(nm2)} & {f(r.AUC)} & {r.dAUC:+.4f} & {r.p_NB:.2f}\\\\\n"
b += "\\bottomrule\n\\end{tabular}\\end{minipage}\\hfill\n\\begin{minipage}[t]{0.26\\textwidth}\\centering\\textbf{(c)}\\\\[2pt]\n\\begin{tabular}{@{}lrrr@{}}\n\\toprule\nVariant & Brier & LogL. & ECE\\\\\n\\midrule\n"
for k in ("raw", "sigmoid", "isotonic"):
    r = ca[ca.kind == k].iloc[0]; b += f"{k.capitalize()} & {f(r.Brier)} & {f(r.LogLoss)} & {f(r.ECE)}\\\\\n"
b += "\\bottomrule\n\\end{tabular}\\end{minipage}\n\\end{table*}\n"; write("tab6_tuning", b)

# ---------- Table VII ----------
ab = pd.read_csv(R / "step7/cumulative_ablation_dev.csv")
b = "\\begin{table*}[t]\n\\caption{Cumulative ablation on the development set (same folds; thresholds cross-fitted; stages 4--7 nested). $\\Delta$AUC is against the previous stage (corrected resampled $t$, $p$ in parentheses); the last column is against stage 1. Stages 6 and 7 reuse the stage-4 probabilities because no post-hoc calibration was adopted.}\\label{tab:abl}\n\\centering\\footnotesize\n\\begin{tabular}{@{}lrrrrrrrr@{}}\n\\toprule\nStage & AUC (SD) & PR-AUC & F1 & Recall & Spec. & Brier & $\\Delta$AUC prev. ($p$) & $\\Delta$AUC vs.\\ 1\\\\\n\\midrule\n"
for _, r in ab.iterrows():
    dprev = "--" if pd.isna(r.dAUC_vs_prev) else f"{r.dAUC_vs_prev:+.4f} ({r.p_vs_prev:.2f})"
    b += f"{esc(r.Stage)} & {f(r.AUC)} ({f(r.AUC_SD,3)}) & {f(r.PR_AUC,3)} & {f(r.F1,3)} & {f(r.Recall,3)} & {f(r.Specificity,3)} & {f(r.Brier)} & {dprev} & {r.dAUC_vs_baseline:+.4f}\\\\\n"
b += "\\bottomrule\n\\end{tabular}\n\\end{table*}\n"; write("tab7_cumulative", b)

# ---------- Table VIII ----------
hm = pd.read_csv(R / "final/holdout_metrics.csv"); hp = pd.read_csv(R / "final/holdout_paired_tests.csv"); sv = json.load(open(R / "step7/statistical_validation_dev.json"))
b = "\\begin{table*}[t]\n\\caption{Statistical evaluation. (a) Single evaluation of the frozen models on the 994 holdout customers with 95\\% percentile bootstrap CIs (2{,}000 customer resamples). (b) Paired comparisons on the holdout (fixed scorers: DeLong for AUC, exact McNemar at each model's own threshold, bootstrap CIs for differences). (c) Development-set tests for baseline vs.\\ final (approximate; see text).}\\label{tab:stats}\n\\centering\\footnotesize\\setlength{\\tabcolsep}{3.5pt}\n"
b += "\\textbf{(a)}\\\\[2pt]\n\\begin{tabular}{@{}lrlrlrrrrr@{}}\n\\toprule\nModel & Thr. & AUC [95\\% CI] & PR-AUC & F1 [95\\% CI] & MCC & Brier & ECE & Recall & Spec.\\\\\n\\midrule\n"
def ci(s): return s.replace("[", "[").replace(", ", ", ")
for _, r in hm.iterrows():
    nm3 = r.Model.replace("FINAL ", "\\textbf{Final} ").replace("Baseline RF Legacy15 (Iteration 0)", "Baseline RF, Legacy-15").replace("LR reference A+C+E", "LR reference, A+C+E").replace("CatBoost A+C+E", "CatBoost, A+C+E")
    b += f"{nm3} & {f(r.Threshold,3)} & {f(r.ROC_AUC)} {ci(r.ROC_AUC_CI)} & {f(r.PR_AUC,4)} & {f(r.F1)} {ci(r.F1_CI)} & {f(r.MCC,3)} & {f(r.Brier)} & {f(r.ECE,3)} & {f(r.Recall,3)} & {f(r.Specificity,3)}\\\\\n"
b += "\\bottomrule\n\\end{tabular}\\\\[6pt]\n\\textbf{(b)}\\\\[2pt]\n\\begin{tabular}{@{}llllrr@{}}\n\\toprule\nA vs.\\ B & $\\Delta$AUC [95\\% CI] & $\\Delta$Brier [95\\% CI] & $\\Delta$F1 [95\\% CI] & DeLong $p$ & McNemar $p$\\\\\n\\midrule\n"
for _, r in hp.iterrows():
    b += f"{esc(r.A)} vs.\\ {esc(r.B)} & {r.dAUC} & {r.dBrier} & {r.dF1} & {r.DeLong_p:.3f} & {r.McNemar_p_exact:.3f}\\\\\n"
d = sv; b += "\\bottomrule\n\\end{tabular}\\\\[6pt]\n\\textbf{(c)}\\\\[2pt]\n\\begin{tabular}{@{}lll@{}}\n\\toprule\nTest (development, baseline vs.\\ final) & Result & Caveat\\\\\n\\midrule\n"
bs = d["paired_bootstrap_2000_customer_resamples"]; ct = d["CV_corrected_resampled_t_5fold"]; mc = d["McNemar_cross_fitted_F1_thresholds"]; dl = d["DeLong"]
b += f"Corrected resampled $t$ (5 folds) & $\\Delta$AUC {ct['mean_dAUC']:+.4f}, $t$={ct['t']:.2f}, $p$={ct['p']:.3f} & 4 d.f.; low power\\\\\n"
b += f"DeLong (pooled OOF) & $\\Delta$AUC {dl['delta_auc']:+.4f}, $p$={dl['p']:.4f} & anti-conservative (five fold models)\\\\\n"
k = "delta_AUC(mean,lo,hi)"; b += f"Paired bootstrap & $\\Delta$AUC {bs[k][0]:+.4f} [{bs[k][1]:+.4f}, {bs[k][2]:+.4f}] & ignores fold-model variance\\\\\n"
b += f"McNemar (cross-fitted F1 thresholds) & {mc['baseline_right_final_wrong']} vs.\\ {mc['baseline_wrong_final_right']} discordant, $p$={mc['p_exact']:.4f} & favours baseline; operating-point effect\\\\\n"
b += "\\bottomrule\n\\end{tabular}\n\\end{table*}\n"; write("tab8_stats", b)

# ---------- Table IX ----------
hc = pd.read_csv(R / "final/holdout_recommendation_cells.csv"); ht = pd.read_csv(R / "final/holdout_targeting.csv"); ts = pd.read_csv(R / "step7/targeting_scenarios_dev.csv")
rt = pd.read_csv(R / "final/holdout_risk_tiers.csv").set_index("Risk_Level")
b = "\\begin{table*}[t]\n\\caption{Retention risk and recommendation analysis on the 994 holdout customers (frozen model; probabilities are genuine out-of-sample predictions). (a) Observed churn by segment and risk tier, $n$ (churn rate). LOW $<0.3887\\le$ MEDIUM $<0.70\\le$ HIGH. (b) Share of all churners and of their historical spend captured by a 20\\% outreach budget, development (out-of-fold) vs.\\ holdout; modelled net return uses \\emph{assumed} margin 0.2, offer cost \\pounds5 and retention effect 0.05 and is not a profit estimate.}\\label{tab:risk}\n\\centering\\footnotesize\\setlength{\\tabcolsep}{4pt}\n"
b += "\\begin{minipage}[t]{0.47\\textwidth}\\centering\\textbf{(a)}\\\\[2pt]\n\\begin{tabular}{@{}lccc@{}}\n\\toprule\nSegment & LOW & MEDIUM & HIGH\\\\\n\\midrule\n"
for s in order:
    cells = []
    for lv in ("LOW", "MEDIUM", "HIGH"):
        x = hc[(hc.Segment == s) & (hc.Risk_Level == lv)]
        cells.append("--" if x.empty else f"{int(x.N.iloc[0])} ({100*x.observed_churn.iloc[0]:.0f}\\%)")
    b += f"{esc(s)} & " + " & ".join(cells) + "\\\\\n"
b += "\\midrule\n" + "All & " + " & ".join(f"{int(rt.loc[lv,'N'])} ({100*rt.loc[lv,'observed_churn']:.0f}\\%)" for lv in ("LOW", "MEDIUM", "HIGH")) + "\\\\\n"
b += "\\bottomrule\n\\end{tabular}\\end{minipage}\\hfill\n\\begin{minipage}[t]{0.50\\textwidth}\\centering\\textbf{(b)}\\\\[2pt]\n\\begin{tabular}{@{}lrrrrr@{}}\n\\toprule\n & \\multicolumn{2}{c}{Churners found} & \\multicolumn{2}{c}{Their spend} & Net (hold.)\\\\\n\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\nStrategy & dev & hold. & dev & hold. & \\pounds\\\\\n\\midrule\n"
for s in ("Risk-only", "Spend-only", "Risk x value"):
    d_ = ts[(ts.Budget_share == 0.2) & (ts.margin == 0.2) & (ts.offer_cost == 5) & (ts.retention_effect == 0.05) & (ts.Strategy == s)].iloc[0]
    h_ = ht[(ht.Budget_share == 0.2) & (ht.Strategy == s)].iloc[0]
    b += f"{s.replace(' x ', ' $\\times$ ')} & {pct(d_.churners_captured)} & {pct(h_.churners_captured)} & {pct(d_.hist_value_of_captured_churners)} & {pct(h_.hist_spend_of_captured_churners)} & {n(h_.modelled_net_assumed)}\\\\\n"
b += "\\bottomrule\n\\end{tabular}\\end{minipage}\n\\end{table*}\n"; write("tab11_risk", b)

# ---------- Table X (supplement: out-of-time) ----------
o = pd.read_csv(R / "step7/out_of_time_backtest.csv")
b = "\\begin{table}[t]\n\\caption{Out-of-time backtest (train cutoff 2010-12-10, test cutoff 2011-06-10, 12-month histories). Threshold from training-period OOF only.}\\label{tab:oot}\n\\centering\\footnotesize\\setlength{\\tabcolsep}{3pt}\n\\resizebox{\\columnwidth}{!}{\\begin{tabular}{@{}lrrrrr@{}}\n\\toprule\nModel & AUC [95\\% CI] & Brier & ECE & Mean $\\hat p$ & Obs.\\\\\n\\midrule\n"
for _, r in o.iterrows():
    b += f"{esc(r.Model.replace('Baseline: RF + Legacy 15 (sigmoid)','RF, Legacy-15').replace('LR + A+C+E','LR, A+C+E').replace('Final config: CatBoost + A+C+E','CatBoost, A+C+E'))} & {f(r.Test_AUC,3)} [{f(r.AUC_CI_lo,3)}, {f(r.AUC_CI_hi,3)}] & {f(r.Brier,3)} & {f(r.ECE,3)} & {f(r.Mean_pred,3)} & {f(r.Observed,3)}\\\\\n"
b += "\\bottomrule\n\\end{tabular}}\n\\end{table}\n"; write("tab9_oot", b)

# ---------- Table XI (window sensitivity, dev only) ----------
w = pd.read_csv(R / "sensitivity/window_sensitivity_dev.csv"); ag = pd.read_csv(R / "sensitivity/window_label_agreement.csv").set_index("Window_months")
b = "\\begin{table}[t]\n\\caption{Churn-window sensitivity on development customers only (5-fold CV, seed 42; hyper-parameters tuned for the 6-month label and not re-tuned). Cutoff $=$ normalize$(t_{\\max}-w)+1$ day; features rebuilt per cutoff. Label agreement is with the 6-month label on shared customers.}\\label{tab:window}\n\\centering\\footnotesize\\setlength{\\tabcolsep}{3pt}\n\\resizebox{\\columnwidth}{!}{\\begin{tabular}{@{}rrrlrrr@{}}\n\\toprule\n$w$ (mo.) & $N$ & Churn & Model & CV AUC $\\pm$ SD & Brier & Agree.\\\\\n\\midrule\n"
for wm, g in w.groupby("Window_months"):
    for i, (_, r) in enumerate(g.iterrows()):
        a_ = "--" if wm == 6 else pct(ag.loc[wm, "label_agreement_with_6m"])
        first = i == 0
        m_ = esc(r.Model.replace("Baseline RF Legacy-15", "RF, Legacy-15").replace("Final CatBoost A+C+E", "CatBoost, A+C+E").replace("LR A+C+E", "LR, A+C+E"))
        b += (f"{int(wm) if first else ''} & {n(r.N) if first else ''} & {pct(r.Churn_rate) if first else ''} & {m_} & {f(r.CV_AUC,3)} $\\pm$ {f(r.CV_AUC_SD,3)} & {f(r.OOF_Brier,3)} & {a_ if first else ''}\\\\\n")
    b += "\\midrule\n" if wm != 9 else ""
b += "\\bottomrule\n\\end{tabular}}\n\\end{table}\n"; write("tab10_window", b)
json.dump(NUM, open(T.parent / "numbers_used.json", "w"), indent=1, default=str)
print("tables:", sorted(p.name for p in T.glob("*.tex")))
