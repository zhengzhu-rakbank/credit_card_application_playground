# Recent-cohort performance with an early (proxy) bad definition: 60+ DPD within 9 months on book

Status: DRAFT for model validation and senior management review. Prepared 2026-12-09.
Models: A Card thin-file scorecard v1.0.1 (with FTS) and v1.0.1-nofts (without FTS), Models A (LR), B (EBM), C (LightGBM).

## 1. Purpose

The development bad definition is 90+ DPD within 12 months on book (MOB 12). Applications approved after the OOT window (from 2025-07-01) do not yet have a full 12-month window. Waiting for this window would delay any read on recent applications by up to a year.

To get an earlier read on whether the locked models still rank recent applicants correctly, we ran a supplementary test with a shorter, more lenient proxy definition: **ever 60+ DPD within the first 9 months on book**. This test is supplementary evidence only. It does not replace the OOT validation (E13), and it was not used for model selection or calibration.

## 2. Sources (for trace and re-performance)

| # | Item | Location |
| --- | --- | --- |
| S1 | Experiment code (cells 24-27: "MOB 9 target for FWD and STRESS", "Pull MOB 9 history and build target", "Join target with FWD and STRESS predictions", "FWD / STRESS performance by segment and watch variable (MOB 9 target)") | Notebook `src/s05_oot` (workspace id 2469580009927350), Git folder `credit_card_application_playground` |
| S2 | Saved MOB 9 dataset (FTS model), written 2026-11-05 07:15 | `/Volumes/mis_automation/datascience_pbg/pbg_cc_ascore/output/v1.0.1/reports/fwd_stress_predictions_target_mob9.parquet` (and `.csv`) |
| S3 | Saved MOB 9 dataset (no-FTS model), written 2026-11-05 14:01 | `/Volumes/mis_automation/datascience_pbg/pbg_cc_ascore/output/v1.0.1_nofts/reports/fwd_stress_predictions_target_mob9.parquet` (and `.csv`) |
| S4 | Stored FWD / STRESS scores used in the join | `<artifacts_root>/reports/fwd_predictions.parquet`, `stress_predictions.parquet` (same folders as S2 / S3) |
| S5 | OOT benchmark metrics (E13), sheet `metrics`; meta sheet gives run time, config sha256 and locked registry sha256 | `.../v1.0.1/reports/05_oot.xlsx` (run 2026-11-05T07:15, registry sha256 de6dce4c...) and `.../v1.0.1_nofts/reports/05_oot.xlsx` (run 2026-11-05T15:04, registry sha256 2e498d7b...) |
| S6 | Window definitions | `config/config.yaml`, key `windows`: DEV 2022-07-01 to 2025-01-01, OOT 2025-01-01 to 2025-07-01, FWD 2025-07-01 to 2026-03-01, STRESS 2026-03-01 to 2026-10-01 |
| S7 | Delinquency bucket encoding (0 current, 1 = 1-29, 2 = 30-59, 3 = 60-89, 4 = 90+ DPD) and the development target `generate_target` (bad = max bucket >= 4 within 12 months) | Notebook `src/1. Save the data into table` (id 1189922808845223), cells 1 and 3 |
| S8 | FWD / STRESS population build and `sample_status` (development definition, population filters) | Notebook `src/2. Append FWD STRESS data to master` (id 3771631573218058); table `mis_automation.datascience_pbg.acard_master` |
| S9 | Source delinquency history | `mis_automation.silver_credit_card.vw_credit_card_history` (latest SNAPSHOT_DATE 2026-11-30 at the time of this note) |
| S10 | Re-performance of the figures in sections 5 and 6 | Recomputed on 2026-12-09 from S2 / S3 in a scratch session; code in Appendix A. Not yet saved as a notebook cell or report file. |

Note: cell 27 of S1 prints and displays its metrics but does not write them to a file. The saved evidence is the row-level dataset (S2 / S3). All figures below are recomputed from it.

## 3. Method

### 3.1 Proxy target (S1, cell 25)

* Population: card history from S9 with APPROVEDATE in [2025-07-01, 2026-09-01), CARD_BUSINESS_SEGMENT = CARDS and CUSTOMER_SEGMENT = SALARIED (same source filter as S8).
* Observation window: snapshots in [APPROVEDATE, APPROVEDATE + 9 months).
* Labels, per card (CREDITCARDNO):
  * -2 immature: fewer than 9 distinct snapshot months
  * 1 bad: max DELINQUENCYBUCKET >= 3 (60+ DPD)
  * 0 good: max bucket = 0
  * -1 indeterminate: max bucket 1-2
* The label logic copies the development `generate_target` (S7), changing only the window (9 instead of 12 months) and the bad threshold (bucket 3 instead of 4).

### 3.2 Scores

* Scores are the stored predictions of the locked models (S4). Nothing was retrained or recalibrated.
* The proxy target is inner-joined on CREDITCARDNO, one-to-one.
* Gini = 2 x AUC - 1 on raw PD. Calibrated PD (`prob_*_cal`) is used for the calibration comparison.
* Confidence intervals (this note): percentile bootstrap, 1,000 resamples, seed 42 (config `random_seed`).

### 3.3 Populations evaluated

| Code | Population | Why |
| --- | --- | --- |
| P1 | FWD, proxy good/bad, all `sample_status` values | As run in S1 cell 27 |
| P2 | P1 without `sample_status` EXCLUDED and EXCLUDED_PERF | Same scope as the model population (spec population filters) |
| P3 | FWD cards that already have the development label (`sample_status` GOOD/BAD, 90+ DPD in 12 months) | Real bad definition on the matured part of FWD |
| P4 | P3 rows scored against the proxy label | Same rows as P3, so the definitions can be compared directly |
| P5 | P2 rows whose development label is still IMMATURE | Most recent applications (mostly 2025-12 to 2026-02), where only the proxy is available |

## 4. Data coverage

* Prediction rows: 14,748 (FWD 10,805, STRESS 3,943). These are the cards in the stored predictions that were found in the MOB 9 history. The master has 10,945 FWD rows, so about 140 FWD cards were not found.
* STRESS (approvals 2026-03 to 2026-06): all 3,943 cards are immature at MOB 9, so STRESS cannot be evaluated yet.
* FWD proxy labels: good 8,078, bad 430, indeterminate 866, immature 1,431.
* FWD proxy good/bad by approval month (bads in brackets): 2025-07 1,398 (70), 2025-08 1,314 (56), 2025-09 1,132 (60), 2025-10 928 (52), 2025-11 974 (42), 2025-12 783 (41), 2026-01 1,109 (61), 2026-02 870 (48).

### 4.1 Population-scope issue in the run as executed

Cell 27 of S1 keeps every card with proxy target 0/1, whatever its `sample_status`. The 8,508 cards in P1 therefore include 570 EXCLUDED and 2,176 EXCLUDED_PERF cards. These are out of scope under the population filters.

The EXCLUDED_PERF group contributes 2,175 goods and 1 bad. This lowers the bad rate (5.05% vs 6.68% in scope) and inflates Gini by about 0.02-0.04. **P2 is the like-for-like reading and should be quoted instead of P1.**

### 4.2 Agreement between proxy and development definition (FWD, in scope)

| Development label (90+ / 12M) | Proxy good | Proxy bad | Total |
| --- | --- | --- | --- |
| BAD | 3 | 229 | 232 |
| GOOD | 3,308 | 0 | 3,308 |
| INDETERMINATE | 204 | 12 | 216 |
| IMMATURE | 1,862 | 144 | 2,006 |

* Of the 331 FWD development bads (all statuses), 229 (69%) are already proxy-bad at MOB 9. A further 95 are proxy-indeterminate at MOB 9, and 3 are proxy-good.
* No development good is proxy-bad.
* The proxy is an early, partial read of the development bad: it captures about two thirds of eventual 90+/12M bads by MOB 9.

## 5. Results

### 5.1 Gini (95% CI) by population, with the OOT benchmark

| Variant | Model | OOT 90+/12M (S5) | P1 as run | P2 in scope (proxy) | P3 matured FWD (90+/12M) | P4 = P3 rows (proxy) | P5 most recent (proxy) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| FTS | A | .493 (.440-.543) | .502 (.449-.549) | .474 (.424-.523) | .480 (.421-.533) | .530 (.461-.594) | .394 (.295-.487) |
| FTS | B | .513 (.462-.560) | .532 (.480-.580) | .508 (.459-.556) | .497 (.437-.551) | .555 (.484-.618) | .451 (.357-.546) |
| FTS | C | .522 (.472-.569) | .526 (.472-.574) | .497 (.446-.546) | .506 (.445-.557) | .552 (.482-.616) | .417 (.314-.516) |
| No FTS | A | .463 (.413-.511) | .468 (.420-.515) | .428 (.376-.482) | .429 (.369-.487) | .472 (.403-.538) | .367 (.273-.463) |
| No FTS | B | .479 (.425-.529) | .497 (.444-.546) | .467 (.415-.521) | .461 (.401-.522) | .507 (.438-.571) | .410 (.310-.502) |
| No FTS | C | .489 (.438-.538) | .509 (.459-.556) | .471 (.423-.523) | .467 (.404-.521) | .509 (.442-.572) | .418 (.322-.514) |
| | n / bads | 4,509 / 394 | 8,508 / 430 | 5,762 / 385 | 3,698 / 331 | 3,540 / 229 | 2,006 / 144 |
| | Bad rate | 8.74% | 5.05% | 6.68% | 8.95% | 6.47% | 7.18% |

The OOT CI comes from the E13 workbook (S5). The other CIs come from the bootstrap in 3.2.

### 5.2 Other discrimination measures, in scope (P2)

| Variant | Model | KS | Top 10% capture | Top 20% capture |
| --- | --- | --- | --- | --- |
| FTS | A | .348 | 36.4% | 50.9% |
| FTS | B | .391 | 34.8% | 50.7% |
| FTS | C | .373 | 36.4% | 53.3% |
| No FTS | A | .319 | 28.1% | 47.8% |
| No FTS | B | .372 | 31.7% | 48.1% |
| No FTS | C | .363 | 29.6% | 50.4% |

### 5.3 Calibration (observed bad rate vs mean calibrated PD)

| Population | Observed | FTS A / B / C mean PD | No FTS A / B / C mean PD |
| --- | --- | --- | --- |
| P2 proxy, in scope | 6.68% | 7.96% / 8.12% / 8.04% | 8.41% / 8.62% / 8.64% |
| P3 90+/12M, matured FWD | 8.95% | 8.34% / 8.51% / 8.39% | 8.85% / 9.06% / 9.06% |
| P5 proxy, most recent | 7.18% | 7.21% / 7.33% / 7.35% | 7.52% / 7.77% / 7.79% |

* Calibration was fitted to the 90+/12M definition, so the proxy (P2) is not expected to match it. Predicted PD is above the proxy rate, as expected for a shorter window.
* On the real definition (P3), mean predicted PD is within 0.7 percentage points of the observed rate for all models.

## 6. Discussion

1. **Rank ordering holds on the matured part of FWD under the real definition (P3).**
   * Approvals 2025-07 to 2025-11 that already have 90+/12M labels give Gini of .48-.51 (FTS) and .43-.47 (no FTS).
   * Every CI overlaps the OOT CI. The point estimates are 0.01-0.04 below OOT.
   * This is the strongest evidence in this note, because it uses the development definition.
2. **The proxy agrees with the real definition and is slightly more lenient on ranking.**
   * On identical rows (P4 vs P3), the proxy gives Gini 0.04-0.06 higher, because it drops late-emerging and indeterminate accounts.
   * Proxy Gini should therefore be read as an upper-leaning early indicator, not as a like-for-like substitute for OOT Gini.
3. **In-scope proxy result (P2): no material deterioration.**
   * Gini is .47-.51 (FTS) and .43-.47 (no FTS), within the OOT CIs.
   * The figure printed by the notebook (P1) is overstated by 0.02-0.04 because out-of-scope EXCLUDED_PERF cards were included. Section 4.1 explains why.
4. **Most recent applications (P5, approvals mainly 2025-12 to 2026-02): weaker point estimates, high uncertainty.**
   * Gini is .39-.45 (FTS) and .37-.42 (no FTS), about 0.06-0.11 below OOT.
   * There are only 144 bads, so CIs are wide (about +/- 0.10). Every CI overlaps the OOT CI, but for FTS A, FTS C and no-FTS A the upper bound is at or just below the OOT point estimate.
   * This is not conclusive evidence of deterioration, but it is the main item to monitor. It should be re-checked once these cohorts reach MOB 12, and once STRESS reaches MOB 9.
5. **Model order is stable.**
   * B and C remain ahead of A in all populations.
   * The FTS models are ahead of the no-FTS models in all populations, except Model C in P5, where the two are equal (.417 vs .418).
   * The FTS uplift on Model C is about 0.02-0.04 Gini (P2 .497 vs .471; P3 .506 vs .467), consistent with the OOT comparison.
6. **Calibration on the real definition is good (P3).** It is not assessable on the proxy, and no recalibration is suggested.

## 7. Limitations

* The proxy is not the development definition: it captures about 69% of eventual bads by MOB 9. It is not used for any model decision.
* FWD only. STRESS is entirely immature at MOB 9 as of the saved run (2026-11-05).
* The figures in sections 4.1-6 were recomputed on 2026-12-09 from the saved row-level files (S2 / S3). They are not yet saved as a report, and S1 cell 27 does not filter on `sample_status`.
* Bootstrap CIs in this note (percentile, 1,000 resamples) may differ slightly in method from the E13 CIs in S5.
* The MOB 9 history pull (S1 cell 25) does not apply the population filters itself. Scope is applied afterwards through `sample_status` from the master (S8).
* About 140 FWD cards in the master were not matched in the MOB 9 history pull.

## 8. Proposed follow-up

1. Add a `sample_status` scope filter (exclude EXCLUDED and EXCLUDED_PERF) to S1 cell 27, and save its outputs to a report workbook with a meta sheet.
2. Re-run the proxy test now that history extends to 2026-11-30. STRESS approvals from 2026-03 will then reach MOB 9.
3. Re-run P3 (real definition) quarterly as more FWD months reach MOB 12, and track P5-cohort Gini as an ongoing monitoring item.

## Appendix A. Re-performance code (scratch, 2026-12-09)

```python
import pandas as pd, numpy as np
from sklearn.metrics import roc_auc_score, roc_curve
base = "/Volumes/mis_automation/datascience_pbg/pbg_cc_ascore/output"
SEED = 42  # config random_seed

def boot(y, p, B=1000):
    r = np.random.default_rng(SEED); n = len(y); g = []
    for _ in range(B):
        i = r.integers(0, n, n)
        if 0 < y[i].sum() < n:
            g.append(2 * roc_auc_score(y[i], p[i]) - 1)
    return np.percentile(g, [2.5, 97.5])

for v in ["v1.0.1", "v1.0.1_nofts"]:
    d = pd.read_parquet(f"{base}/{v}/reports/fwd_stress_predictions_target_mob9.parquet")
    f = d[d.window == "FWD"]
    out_scope = f.sample_status.isin(["EXCLUDED", "EXCLUDED_PERF"])
    pops = {
        "P1": (f[f.target.isin([0, 1])], "proxy"),
        "P2": (f[f.target.isin([0, 1]) & ~out_scope], "proxy"),
        "P3": (f[f.sample_status.isin(["GOOD", "BAD"])], "dev"),
        "P4": (f[f.sample_status.isin(["GOOD", "BAD"]) & f.target.isin([0, 1])], "proxy"),
        "P5": (f[f.target.isin([0, 1]) & (f.sample_status == "IMMATURE")], "proxy"),
    }
    for name, (g, lab) in pops.items():
        y = ((g.sample_status == "BAD") if lab == "dev" else g.target).astype(int).to_numpy()
        for m in "ABC":
            p = g[f"prob_{m}_raw"].to_numpy()
            gini = 2 * roc_auc_score(y, p) - 1
            fpr, tpr, _ = roc_curve(y, p)
            print(v, name, m, len(g), y.sum(), round(y.mean(), 4), round(g[f"prob_{m}_cal"].mean(), 4),
                  round(gini, 4), boot(y, p).round(4), round(max(tpr - fpr), 4))
```
