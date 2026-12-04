"""Check that headline numbers quoted in main.tex equal the saved Phase 1 results (recomputed from files)."""
import json, pathlib, pandas as pd, re
P = pathlib.Path(__file__).resolve().parent; S = P.parent
txt = (P/"main.tex").read_text() + "".join(p.read_text() for p in sorted((P/"tables").glob("*.tex")))
norm = lambda s: s.replace("{,}", ",").replace("\\%", "%").replace("$", "").replace(" ", "")
T = norm(txt)
hm = pd.read_csv(S/"final/holdout_metrics.csv").set_index("Model"); fin = hm.loc["FINAL CatBoost A+C+E"]; bas = hm.loc["Baseline RF Legacy15 (Iteration 0)"]; lr = hm.loc["LR reference A+C+E"]
pt = pd.read_csv(S/"final/holdout_paired_tests.csv"); tiers = pd.read_csv(S/"final/holdout_risk_tiers.csv").set_index("Risk_Level")
tg = pd.read_csv(S/"final/holdout_targeting.csv"); tg = tg[tg.Budget_share == 0.2].set_index("Strategy")
sv = json.load(open(S/"step7/statistical_validation_dev.json")); ab = pd.read_csv(S/"step7/cumulative_ablation_dev.csv")
oot = pd.read_csv(S/"step7/out_of_time_backtest.csv"); pr = json.load(open(S/"step3/protocol.json")); bp = json.load(open(S/"step7/business_parameters.json"))
seg = pd.read_csv(S/"step7/segment_profiles_dev.csv").set_index("Segment"); hseg = pd.read_csv(S/"final/holdout_segment_churn.csv").set_index("Segment")
cl = pd.read_csv(S/"step5/clustering_benchmark_dev.csv")
wn = pd.read_csv(S/"sensitivity/window_sensitivity_dev.csv"); wa = pd.read_csv(S/"sensitivity/window_label_agreement.csv").set_index("Window_months")
wp = wn.pivot(index="Window_months", columns="Model", values="CV_AUC")
checks = [
 ("final holdout AUC", f"{fin.ROC_AUC:.4f}"), ("baseline holdout AUC", f"{bas.ROC_AUC:.4f}"), ("LR holdout AUC", f"{lr.ROC_AUC:.4f}"),
 ("final Brier", f"{fin.Brier:.4f}"), ("baseline Brier", f"{bas.Brier:.4f}"), ("final F1", f"{fin.F1:.4f}"), ("baseline F1", f"{bas.F1:.4f}"),
 ("final ECE", f"{fin.ECE:.3f}"), ("baseline ECE", f"{bas.ECE:.3f}"), ("threshold", f"{fin.Threshold:.4f}"),
 ("DeLong p base vs final", f"{pt.DeLong_p.iloc[0]:.3f}"), ("DeLong p LR vs final", f"{pt.DeLong_p.iloc[1]:.2f}"),
 ("dAUC CI base-final", pt.dAUC.iloc[0]), ("dBrier CI", pt.dBrier.iloc[0]),
 ("final AUC CI", fin.ROC_AUC_CI), ("baseline AUC CI", bas.ROC_AUC_CI),
 ("HIGH n", str(int(tiers.loc["HIGH","N"]))), ("HIGH churn", f"{100*tiers.loc['HIGH','observed_churn']:.1f}%"), ("HIGH mean pred", f"{tiers.loc['HIGH','mean_pred']:.3f}"),
 ("MED churn", f"{100*tiers.loc['MEDIUM','observed_churn']:.1f}%"), ("LOW churn", f"{100*tiers.loc['LOW','observed_churn']:.1f}%"), ("HIGH share", f"{100*tiers.loc['HIGH','share']:.1f}%"),
 ("risk x value spend", f"{100*tg.loc['Risk x value','hist_spend_of_captured_churners']:.1f}%"), ("risk-only spend", f"{100*tg.loc['Risk-only','hist_spend_of_captured_churners']:.1f}%"),
 ("spend-only spend", f"{100*tg.loc['Spend-only','hist_spend_of_captured_churners']:.1f}%"), ("risk-only churners", f"{100*tg.loc['Risk-only','churners_captured']:.1f}%"),
 ("risk x value churners", f"{100*tg.loc['Risk x value','churners_captured']:.1f}%"),
 ("dev CV dAUC", f"{sv['CV_corrected_resampled_t_5fold']['mean_dAUC']:+.4f}"), ("dev CV p", f"{sv['CV_corrected_resampled_t_5fold']['p']:.3f}"),
 ("McNemar dev", f"{sv['McNemar_cross_fitted_F1_thresholds']['baseline_right_final_wrong']}"), ("McNemar dev2", f"{sv['McNemar_cross_fitted_F1_thresholds']['baseline_wrong_final_right']}"),
 ("churn", f"{100*pr['churn_rate']:.2f}%"), ("n dev", f"{pr['n_dev']:,}"), ("n holdout", str(pr["n_holdout"])),
 ("VaR q75", f"{bp['priority_VaR_q75']:.1f}"), ("VaR q25", f"{bp['priority_VaR_q25']:.1f}"), ("OOT ECE base", f"{oot.ECE.iloc[0]:.3f}"), ("OOT AUC final", f"{oot.Test_AUC.iloc[2]:.3f}"),
 ("OOT mean pred final", f"{oot.Mean_pred.iloc[2]:.3f}"),
 ("seg churn HV dev", f"{100*seg.loc['High-Value Customer','Churn_rate']:.1f}%"), ("seg churn Inactive dev", f"{100*seg.loc['Inactive / At-Risk','Churn_rate']:.1f}%"),
 ("seg churn HV hold", f"{100*hseg.loc['High-Value Customer','observed_churn']:.1f}%"), ("seg churn Inactive hold", f"{100*hseg.loc['Inactive / At-Risk','observed_churn']:.1f}%"),
 ("cum stage1 AUC", f"{ab.AUC.iloc[0]:.4f}"), ("cum stage7 AUC", f"{ab.AUC.iloc[6]:.4f}"),
 ("K4 ARI", f"{cl[(cl.Features=='RFM')&(cl.Algorithm=='KMeans')&(cl.K==4)].Boot_ARI.iloc[0]:.3f}"),
 ("win agree 3", f"{100*wa.loc[3,'label_agreement_with_6m']:.1f}%"), ("win agree 9", f"{100*wa.loc[9,'label_agreement_with_6m']:.1f}%"), ("win flips 3", f"{wa.loc[3,'flipped_to_churn']}"), ("win flips 9", f"{wa.loc[9,'flipped_to_retained']}"), ("win N9", f"{wn[wn.Window_months==9].N.iloc[0]:,}"), ("win churn3", f"{100*wn[wn.Window_months==3].Churn_rate.iloc[0]:.1f}%"), ("win churn9", f"{100*wn[wn.Window_months==9].Churn_rate.iloc[0]:.1f}%"), ("win d3", f"{wp.loc[3,'Final CatBoost A+C+E']-wp.loc[3,'Baseline RF Legacy-15']:+.4f}"), ("win d6", f"{wp.loc[6,'Final CatBoost A+C+E']-wp.loc[6,'Baseline RF Legacy-15']:+.4f}"), ("win d9", f"{wp.loc[9,'Final CatBoost A+C+E']-wp.loc[9,'Baseline RF Legacy-15']:+.4f}"), ("win 6m final", f"{wp.loc[6,'Final CatBoost A+C+E']:.3f}"),
 ("K4 silhouette", f"{cl[(cl.Features=='RFM')&(cl.Algorithm=='KMeans')&(cl.K==4)].Silhouette.iloc[0]:.3f}"),
]
bad = [(l, v) for l, v in checks if norm(str(v)) not in T]
print(f"{len(checks)-len(bad)}/{len(checks)} numeric checks found in manuscript text/tables")
for l, v in bad: print("  NOT FOUND:", l, v)
# abstract-specific numeric claims
abs_ = norm(re.search(r"\\begin\{abstract\}(.*?)\\end\{abstract\}", (P/"main.tex").read_text(), re.S).group(1))
for s in ["0.8379","0.8325","0.051","0.1637","0.1670","59.3%","24.6%","0.775","48.14%","4,969"]:
    if norm(s) not in abs_: print("  abstract missing:", s)
words = len(re.sub(r"\\[a-zA-Z]+|[{}$]", " ", re.search(r"\\begin\{abstract\}(.*?)\\end\{abstract\}", (P/"main.tex").read_text(), re.S).group(1)).split()); print("abstract words ~", words)
