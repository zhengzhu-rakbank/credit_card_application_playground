# Income impact analysis 1: Model C with income vs no income vs current A-Score

分析日期：2026-12-25。所有数字都是在临时会话（scratch session）里计算的，不属于正式模块报告，也没有写入任何表或文件。以下内容按提问顺序记录。

## 0. 数据与口径

* 申请人表：`mis_automation.datascience_pbg.acard_master_ri`，原始 128,732 行，全部是 THIN FILE。
* 去重：键为 (`application_id`, `crn`)，每个键只保留第一次申请，排序依次为 `application_date`、`dectec_application_date`、`aecb_CreatedON`，最后用整行 SHA256 打破平局。去重后 125,260 行，删除后来的重复 3,472 行；`crn` 为空的 71,055 行保留并打分。
* 含收入分数：`mis_automation.datascience_pbg.acard_applicant_scores_with_income`（锁定 Model C 1.0.1-nofts，由 `src/s11b_with_income_scores` 生成）。
* 不含收入分数：`mis_automation.datascience_pbg.acard_applicant_scores_no_income`（只做对比的模型，只去掉 `aecb_last_reported_income`，19 个特征，由 `src/s11a_no_income_model` 生成，输出目录 `/Volumes/mis_automation/datascience_pbg/pbg_cc_ascore/output/exp_no_income`）。袋外 AUC：含收入 0.7457，不含收入 0.7444。
* 现行 A-Score：`dectec_score_new`；A-Score 拒绝标记：`dectec_app_score_decline_flag`。
* 收入档：`aecb_last_reported_income`，分为 <5k、5k–10k、10k–20k、20k+（下边界包含）和 MISSING。收入缺失 65,810 人（52.5%），没有 0 或负数。
* 结果：`mis_automation.datascience_pbg.acard_master` 中 `sample_status` 为 GOOD 或 BAD 的记录，按 `crn` 关联，只给实际批准（`final_decision = Approve`）的申请人。状态互相矛盾的 `crn` 剔除。已知结果 18,341 人，坏账 1,684 人（DEV 10,110、OOT 4,488、FWD 3,674、OUT_OF_SCOPE 69）。
* 标记：OBSERVED = 实际发生；SIMULATED = 按模型重新排序的模拟；拒绝的申请人永远不计算坏账率。

## 1. 完整 Prompt（原文）与审阅意见

### 1.1 Prompt 原文

```text
Create notebook src/s11_income_impact.ipynb. It is a REPORT-ONLY impact analysis of the
feature aecb_last_reported_income in our thin-file credit card application model.
Read AGENTS.md first. Do not change locked models, registries, config or source tables.
Do not train models, except the small diagnostic in PART 5(c). Read all parameters from
config.income_impact and stop if one is missing or still a placeholder.

BACKGROUND
Among approved thin-file customers, higher income is associated with a higher bad rate, and
our new model uses this. Stakeholders find it hard to explain and worry that the model
declines good high-income applicants. Show the effect on real decisions. Report evidence
for and against; do not defend the feature.

THE THREE SCORES
- Current A-Score: the model LIVE in production today.
- With-income model: the NEW model, including aecb_last_reported_income.
- No-income model: the NEW model without that feature.
The effect of income in the new model is measured ONLY by with-income vs no-income.
A comparison with the A-Score shows the effect of replacing the whole model.

DATA
- One row per application, 2022 to now, approved and declined, with income, actual decision,
  decline reason, sample_status and the three scores.
- Outcomes exist ONLY for historically approved applicants. Never treat a declined applicant
  as good or bad, and never show an observed bad rate for them.

STEP 0 - CHECKS (show the results, then stop and wait for my confirmation)
1. Rows, duplicate applications, repeat applicants, and approved/declined counts by quarter.
   Reconcile approved counts with acard_master. Keep THIN FILE only.
2. Actual approval rate by quarter. Is it about 30%? State the denominator.
3. Direction, range and coverage of each score, by decision, income band and quarter.
   Confirm that the A-Score exists for declined applicants. If it does not, limit A-Score
   comparisons to the period and group it covers and state this clearly.
4. A-Score go-live date, and whether it was used in decisions in each quarter.
5. Income: missing, zero, special and extreme values; confirm the unit is AED per month and
   that the value was known at application date, not refreshed later.
6. Confirm both new models use the same data, folds, calibration and scaling. Record their
   versions and the monotone constraint on income.
7. Group every decline reason into POLICY, SCORE or OTHER/UNKNOWN. Show the mapping.

DEFINITIONS
- Income bands from band_edges (lower edge inclusive) plus MISSING. HIGH = high_income_from
  and above.
- Headline window: applications from 2025-01-01, not used in training. Confirm the models are
  locked before reading OOT outcomes. For earlier approved applicants use out-of-fold scores
  only; if not available, label the results in-sample and keep them out of the summary.
- Bad rate = BAD / (GOOD + BAD). Always show the share of applicants with a known outcome.
- Simulation: policy declines stay declined under every model. Rank the remaining applicants
  by each score and set ONE cut-off per model, so that approvals equal the target share of
  ALL thin-file applicants. Show the equivalent rate among policy-eligible applicants. Mark
  a target as not feasible if there are too few eligible applicants.
- Compare models on the same applicants with all required scores.
- Show n, bads and 95% bootstrap CIs. Flag cells with fewer than min_bads_per_cell bads as
  "low sample" and draw no conclusion from them.

PART 1 - WHAT ALREADY HAPPENED
a) By income band: applicants, approval rate, policy decline rate, score decline rate.
b) Income mix of approved and of declined applicants, and top decline reasons by band.
c) The same by year.

PART 2 - IS HIGHER INCOME REALLY HIGHER RISK?
a) Approved applicants: bad rate by income band, overall and by half-year.
b) The same within credit limit bands, if available. Does the income pattern remain?
c) Mean predicted PD vs actual bad rate by band, for both new models.
d) Average of each of the three scores by income band, for all applicants and for approved
   only. Is the A-Score really flat across income in both groups?
e) Say clearly that outcomes come from approved customers only, so past selection may
   explain part of the pattern.

PART 3 - IMPACT OF REPLACING THE CURRENT MODEL, AT 30%, 35% AND 40% APPROVAL
For the actual past decision, A-Score, no-income model and with-income model:
a) approval rate within each band, and income mix of approved applicants;
b) change versus the actual decision and versus the A-Score, in people and in points;
c) observed bad rate of approved applicants with known outcomes, and that known share.

PART 4 - EFFECT OF INCOME ITSELF (main result: with-income vs no-income model)
a) By band: approved by both, declined by both, approved only WITH income, approved only
   WITHOUT income.
b) For the two groups that change: number, share with known outcome, observed bad rate, CI.
c) KEY TEST: take the high-income applicants declined only because income is in the model.
   Is their observed bad rate higher than that of the applicants approved in their place,
   and than the average approved customer? Say "not conclusive" if the CIs or sample sizes
   do not support a conclusion.
d) Good customers lost and bad customers avoided, by band, known outcomes only.
e) Sensitivity: multiply the calibrated PD of simulated-approved applicants WITHOUT a known
   outcome by unknown_outcome_risk_multipliers (cap at 1) and show the expected portfolio
   bad rate. Label it an ESTIMATE.
f) If credit limit is available, repeat (d) in AED.

PART 5 - DOES THE CURRENT LIVE A-SCORE MISS THE INCOME RISK?
Do not use the AUC difference between the two new models to state how much the A-Score
loses by not reflecting income.
a) Report periods before and after the A-Score go-live separately.
b) KEY TEST: within each A-Score quintile (approved, known outcomes), show the bad rate by
   income band with n, bads and CI. If the bad rate still rises with income at the same
   A-Score, the A-Score misses this risk.
c) Diagnostic only, not a new scorecard: fit on DEV and evaluate once on OOT
   (1) logistic regression of BAD on A-Score;
   (2) the same plus income band, including MISSING.
   Report the AUC change with a paired bootstrap CI and the income coefficients. Do not save
   or deploy these models.
d) AUC and Gini of the three scores on the same applicants, with paired CIs. Show the steps
   A-Score -> no-income -> with-income. State that the last step is the EXTRA value of income
   given the other new-model features, not its full value, and that the first step also
   reflects other features and the algorithm.
e) State that the A-Score AUC may be understated if it was used to select the approved
   customers. Do not claim a size for this effect.

PART 6 - WATCH CHECK
Approval rate by nationality group and gender, with-income vs no-income model. Monitoring
only: aggregate results, with small groups hidden.

OUTPUT (under artifacts_root / output_folder)
- income_impact.xlsx: meta sheet first, then one sheet per table.
- Five charts:
  1. actual approval rate by income band;
  2. bad rate by income band, with CI;
  3. bad rate by income band within A-Score quintiles;
  4. approval rate by band for the three models at the headline rate;
  5. applicants whose decision changes because of income, by band, with observed bad rates.
- income_impact_summary.md: one page, plain English, no technical terms. Cover: what we see;
  whether the current A-Score misses it; how many people are affected; whether the affected
  high-income applicants were riskier; what we cannot know; and the options (keep the
  feature; keep it with manual review of high-income applicants near the cut-off; remove it).
- Mark every result as OBSERVED, SIMULATED or ESTIMATED. No customer identifiers.

ACCEPTANCE CELL
Assert: band counts sum to the total; the four decision groups sum to the population; approval
rates match the target within tie tolerance; no declined applicant has an observed bad rate;
no in-sample score is used in the summary; locked files and source tables are unchanged.
Then write the run summary JSON.

If something is missing or unclear, write it to reports/open_questions.md, mark the item
NOT AVAILABLE and do not guess.
```

### 1.2 审阅意见（未运行）

会导致运行停下或出错的问题：
1. `config.yaml` 里还没有 `income_impact` 这一节，Prompt 要求缺参数就停，所以第一步就会停。`config.yaml` 只能由用户修改。
2. 缺参数：bootstrap 次数（以及是否用 `random_seed`）、批准率的"并列容差"、PART 6 小组隐藏的人数门槛、结果成熟的截止日期。
3. `output_folder` 未定。如果放在 `v1.0.1_nofts` 下面，"锁定文件不变"的检查要只比对原有的 597 个文件，不能比整个文件夹的哈希。
4. 申请人表里没有 `sample_status`，要按 `crn` 从 `acard_master` 关联。`crn` 不是一对一：71,055 行为空，DEV 10,689 个 CRN 中只有 10,115 个能在申请人表里找到。
5. OOT 只到 2025-06-30。2025-07-01 以后的申请可能没有成熟的结果，头条窗口"2025-01-01 起"要分成有结果的期间和只能模拟的期间。

和数据或配置不一致的写法：
6. "每个申请一行"应改为"每个 (`application_id`, `crn`) 一行，保留最早一次申请"，共 125,260 行，分数取自两张新表。
7. "约 30% 批准率"对不上：去重后批准 45,126 人，占全部申请人 125,260 的 36.0%，占批准加拒绝 109,762 的 41.1%。还要明确模拟的分母是否包括 In Process、No final decision、Other、Refer 这四类（共 15,498 人）。
8. 拒绝理由分类：`config.reject_inference.decision_types` 已有 `score_reject`、`hard_policy`、`retained_rule` 等分类，并且 `unclassified_action: stop`，和 Prompt 的 POLICY/SCORE/OTHER 不一致。需要确定 `retained_rule` 是否算 POLICY、多理由记录怎么归类，并且拆分时要去掉 `" | "` 两边的空格。
9. 袋外分数只覆盖 10,689 条 DEV GOOD+BAD 样本，其余开发期申请人只有最终模型分数。建议模拟统一用最终分数，`is_dev_train` 为 true 的人标为样本内，验证只用袋外分数或 OOT。`is_dev_train` 是按 `crn` 匹配的，不是逐条精确匹配。
10. 只有含收入模型是锁定的。不含收入模型只是对比模型，没有登记，但只用 DEV 训练，所以读 OOT 结果不会泄漏。

需要先确认数据有没有的：
11. `dectec_score_new` 只有 86,241 行有值，DEV 期可能大多为空，PART 5(c) 可能做不了；上线日期在数据里没有现成字段。
12. 收入的单位（每月 AED）和取数时点没法从数据里证明，最多只能用 `aecb_CreatedON` 和申请日期部分佐证。
13. 国籍和性别列是否存在尚未确认，它们只能做观察变量。
14. `credit_limit` 存在，但拒绝的申请人大多为空，PART 4(f) 只能算已批准的部分。

待用户回答的问题：模拟分母是否包括四类未决申请人；`retained_rule` 是否一直保持拒绝；结果成熟截止日期；缺失参数由谁补；`output_folder` 选哪个。

## 2. 分析一：按收入档看拒绝、批准和坏账率（总体和每半年）

**提问：** can we just run the code and based on the difference score to see the impact of the income, i.e., how many rejected have high, lower, different income band, and for each income band, how many are rejected, approved, and bad rate for each, it is only for model c with income, if possible, you can do it for without income, also give me the result overall and per half year etc.

**口径：** 两个模型分别按校准后 PD 从低到高排序，批准前 35%（全部 125,260 人的 35%，即 43,841 人），PD 切分点都约为 0.055。没有单独剔除政策拒绝。模拟坏账率只能用当年也被批准、有结果的人来算。

### 2.1 按收入档

| 收入档 | 申请人 | 实际批准 | 实际拒绝 | 实际坏账率 OBSERVED（坏账/已知结果） | 含收入：批准 / 拒绝 | 含收入：坏账率 SIMULATED | 不含收入：批准 / 拒绝 | 不含收入：坏账率 SIMULATED |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| <5k | 1,205 | 386 | 681 | 4.0% (6/149) | 557 / 648 | 2.2% | 519 / 686 | 1.2% |
| 5k–10k | 44,216 | 16,838 | 21,302 | 9.2% (788/8,599) | 14,287 / 29,929 | 3.1% | 13,423 / 30,793 | 3.1% |
| 10k–20k | 8,201 | 2,672 | 4,028 | 17.3% (234/1,356) | 1,434 / 6,767 | 2.6% | 1,678 / 6,523 | 2.3% |
| 20k+ | 5,828 | 1,750 | 3,420 | 9.9% (73/738) | 898 / 4,930 | 0.9% | 991 / 4,837 | 0.4% |
| MISSING | 65,810 | 23,480 | 35,205 | 7.8% (583/7,499) | 26,665 / 39,145 | 3.3% | 27,230 / 38,580 | 3.4% |
| 合计 | 125,260 | 45,126 | 64,636 | 9.2% (1,684/18,341) | 43,841 / 81,419 | 3.1% | 43,841 / 81,419 | 3.1% |

### 2.2 只因收入而改变决定的人（SIMULATED，两个方向各 1,633 人）

| 收入档 | 只有含收入模型批准：人数（已知结果，坏账） | 只有不含收入模型批准：人数（已知结果，坏账） |
| --- | --- | --- |
| <5k | 42 (8, 1) | 4 (1, 0) |
| 5k–10k | 1,216 (282, 11 → 3.9%) | 352 (88, 7 → 8.0%) |
| 10k–20k | 33 (9, 0) | 277 (58, 0) |
| 20k+ | 43 (2, 1) | 136 (33, 0) |
| MISSING | 299 (32, 1) | 864 (135, 8 → 5.9%) |

### 2.3 按半年

| 半年 | 申请人 | 实际批准 | 实际拒绝 | 实际坏账率 | 含收入模拟批准 | 不含收入模拟批准 | 只有含收入批准 | 只有不含收入批准 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2022H1 | 1,460 | 991 | 213 | 1.4% (1/69) | 567 | 559 | 23 | 15 |
| 2022H2 | 2,441 | 1,582 | 62 | 7.1% | 970 | 954 | 44 | 28 |
| 2023H1 | 5,766 | 3,020 | 1,000 | 14.0% | 1,792 | 1,785 | 64 | 57 |
| 2023H2 | 8,941 | 3,642 | 3,038 | 9.7% | 2,772 | 2,749 | 134 | 111 |
| 2024H1 | 9,238 | 3,271 | 3,942 | 9.2% | 2,775 | 2,744 | 148 | 117 |
| 2024H2 | 13,458 | 5,144 | 6,379 | 7.5% | 4,147 | 4,178 | 195 | 226 |
| 2025H1 | 20,077 | 7,762 | 10,339 | 8.7% | 7,150 | 7,176 | 285 | 311 |
| 2025H2 | 22,919 | 7,523 | 13,702 | 9.0% | 8,520 | 8,459 | 369 | 308 |
| 2026H1 | 23,994 | 6,579 | 15,531 | 无结果 | 9,040 | 9,059 | 231 | 250 |
| 2026H2 | 16,966 | 5,612 | 10,430 | 无结果 | 6,108 | 6,178 | 140 | 210 |

每半年的实际坏账（坏账/已知结果）按收入档：

| 半年 | <5k | 5k–10k | 10k–20k | 20k+ | MISSING |
| --- | --- | --- | --- | --- | --- |
| 2022H1 | 0/3 | 1/31 | 0/3 | 0/1 | 0/31 |
| 2022H2 | 0/11 | 40/375 | 7/55 | 1/34 | 28/603 |
| 2023H1 | 1/22 | 121/818 | 63/184 | 10/76 | 81/876 |
| 2023H2 | 2/22 | 107/1,131 | 35/175 | 13/90 | 54/757 |
| 2024H1 | 0/14 | 83/912 | 26/160 | 9/83 | 56/720 |
| 2024H2 | 1/25 | 109/1,414 | 19/181 | 5/105 | 93/1,293 |
| 2025H1 | 2/30 | 181/2,319 | 50/340 | 17/188 | 142/1,624 |
| 2025H2 | 0/22 | 146/1,599 | 34/258 | 18/161 | 129/1,594 |
| 2026H1 | - | - | - | - | 0/1 |

### 2.4 解读

1. 实际坏账率（OBSERVED）不是收入越高越高：10k–20k 最高（17.3%），20k+ 回落到 9.9%，和 5k–10k 的 9.2% 接近。每个半年里 10k–20k 都高于 5k–10k。
2. 含收入模型（SIMULATED）少批高收入、多批中低收入：和不含收入模型相比，10k–20k 少批 244 人，20k+ 少批 93 人，5k–10k 多批 864 人。
3. 10k–20k 和 20k+ 里只有不含收入模型批准的 413 人中，91 人有已知结果，坏账 0。这算是"他们并不更差"的迹象，但坏账数远低于 30，不能下结论。
4. 模拟坏账率约 3% 偏低，不能和实际的 9.2% 直接比：只能用当年被批准的人算，而且 DEV 期的分数是样本内分数。
5. 一半以上申请人没有收入数据；2026 年的申请还没有结果。

## 3. 分析二：哪个模型坏账率更低、同分数段里高收入是否更差、30% 批准率

**提问：** which model is better to have overall less bad rate, and on each score band, will the high income has more bad rate, given if 30% approve rate, how it will impact on the bad rate for the approved population, 把这些整理成 notebook 和 Excel

**口径：** 坏账率只用 DEV 期以外、有已知结果的已批准申请人：8,231 人，坏账 721 人（OOT、FWD、OUT_OF_SCOPE）。DEV 期分数是样本内分数，所以排除。

### 3.1 哪个模型坏账率更低

| 比较方式 | 含收入 | 不含收入 |
| --- | --- | --- |
| AUC：全部已知结果（含 DEV 样本内，18,341 人） | 0.7602 | 0.7581 |
| AUC：DEV 期以外（8,231 人） | 0.7396 | 0.7369 |
| AUC：只看 OOT（4,488 人） | 0.7447 | 0.7405 |
| 在 8,231 人里批准分数最好的 30% | 2.59% (64/2,469)，CI 2.0%–3.3% | 2.59% (64/2,469)，CI 2.0%–3.3% |
| 同上，批准 35% | 2.88% (83/2,881) | 2.99% (86/2,881) |
| 同上，批准 40% | 3.04% (100/3,292) | 3.13% (103/3,292) |

批准 30% 时两者之差为 0.00%，95% 置信区间为 −0.32 到 +0.31 个百分点（bootstrap 1,000 次，seed 42）。两个模型整体坏账率几乎相同，含收入模型略好但不显著。

### 3.2 同一个分数段里，高收入的坏账率是否更高

按**不含收入模型**的分数分五等份（Q1 风险最低，Q5 最高），格式为"坏账/人数（坏账率）"，* 表示坏账少于 30：

| 分数段 | <5k | 5k–10k | 10k–20k | 20k+ | MISSING |
| --- | --- | --- | --- | --- | --- |
| Q1 最好 | 0/16 (0.0%)* | 9/612 (1.5%)* | 0/73 (0.0%)* | 1/37 (2.7%)* | 22/909 (2.4%)* |
| Q2 | 0/14 (0.0%)* | 33/824 (4.0%) | 5/83 (6.0%)* | 0/47 (0.0%)* | 33/678 (4.9%) |
| Q3 | 0/10 (0.0%)* | 36/799 (4.5%) | 14/106 (13.2%)* | 1/48 (2.1%)* | 46/683 (6.7%) |
| Q4 | 1/10 (10.0%)* | 77/855 (9.0%) | 15/129 (11.6%)* | 8/65 (12.3%)* | 75/587 (12.8%) |
| Q5 最差 | 1/5 (20.0%)* | 173/870 (19.9%) | 51/212 (24.1%) | 25/154 (16.2%)* | 95/405 (23.5%) |

按**含收入模型**的分数分五等份：

| 分数段 | <5k | 5k–10k | 10k–20k | 20k+ | MISSING |
| --- | --- | --- | --- | --- | --- |
| Q1 最好 | 0/18 (0.0%)* | 15/682 (2.2%)* | 0/55 (0.0%)* | 0/31 (0.0%)* | 21/861 (2.4%)* |
| Q2 | 0/15 (0.0%)* | 29/830 (3.5%)* | 4/78 (5.1%)* | 1/51 (2.0%)* | 30/672 (4.5%) |
| Q3 | 0/7 (0.0%)* | 39/801 (4.9%) | 8/91 (8.8%)* | 1/46 (2.2%)* | 47/701 (6.7%) |
| Q4 | 1/11 (9.1%)* | 80/835 (9.6%) | 13/130 (10.0%)* | 6/62 (9.7%)* | 74/608 (12.2%) |
| Q5 最差 | 1/4 (25.0%)* | 165/812 (20.3%) | 60/249 (24.1%) | 27/161 (16.8%)* | 99/420 (23.6%) |

解读：
* 10k–20k：在不含收入模型的 Q2 到 Q5 里都高于 5k–10k，但只有 Q5（51 个坏账）达到 30 个坏账，其余为小样本，只能说"有迹象"表明不含收入模型漏掉了这一档的部分风险。
* 20k+：没有看到更高的坏账率，Q5 反而更低（16.2%）；每格坏账都不到 30，不能下结论。
* 换成含收入模型分段后，10k–20k 和 5k–10k 的差距缩小（Q4 10.0% 对 9.6%，Q5 24.1% 对 20.3%），说明收入特征主要修正的是 10k–20k 这一档。

### 3.3 批准率降到 30% 时坏账率的变化

按全部 125,260 位申请人设切分点，坏账率只用切分后有已知结果、且不在 DEV 期的人：

| 批准率 | 批准人数 | 含收入：坏账率（PD 切分点） | 不含收入：坏账率（PD 切分点） |
| --- | --- | --- | --- |
| 30% | 37,578 | 3.10% (104/3,357)，CI 2.6%–3.7%（0.0486） | 3.08% (103/3,341)，CI 2.5%–3.7%（0.0485） |
| 35% | 43,841 | 3.33% (129/3,875)，CI 2.8%–3.9%（0.0555） | 3.35% (130/3,886)，CI 2.8%–4.0%（0.0554） |
| 40% | 50,104 | 3.63% (158/4,352)，CI 3.1%–4.2%（0.0633） | 3.68% (161/4,375)，CI 3.2%–4.3%（0.0633） |

从 35% 降到 30%，两个模型的坏账率都下降约 0.2–0.3 个百分点。DEV 期以外已批准人群的实际坏账率为 8.8%（721/8,231），那是过去审批规则选出来的人群，不能和上表直接比。CI 为 Wilson 95% 区间。

Notebook 和 Excel 尚未生成，等待确认输出位置（建议 `/Volumes/mis_automation/datascience_pbg/pbg_cc_ascore/output/exp_no_income/reports/income_impact/`）。

## 4. 分析三：最近 3 个月，Model C 含收入和现行 A-Score 各拒绝了谁

**提问：** can you look at the last 3 months, how the model with income will reject, among them how many are high income, compare do the current a score rejected, how many of them are high income, and for high income, how many are rejected by model c with income and a score

**口径：**
* 窗口：数据里最近 3 个月，2026-08-12 到 2026-11-11，去重后 11,159 人，其中 10,658 人有 A-Score 拒绝标记 `dectec_app_score_decline_flag`。
* A-Score 拒绝 = 该标记为 1，共 1,584 人（14.9%）。拒绝理由里的 `INTERNAL SCORE DECLINE` 和这个标记对不上（窗口内只出现 3 次），所以用标记。
* 为了公平比较，两个 Model C 也各自只拒绝 PD 最高的 1,584 人。
* 这个窗口还没有结果，只能比较拒绝了谁，不能算坏账率。

### 4.1 按收入档：拒绝人数和占本档比例

| 收入档 | 申请人 | A-Score 拒绝 | Model C 含收入拒绝 | 不含收入拒绝 | 两者都拒 | 只有 A-Score 拒 | 只有 Model C 拒 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| <5k | 105 | 15 (14.3%) | 9 (8.6%) | 9 | 3 | 12 | 6 |
| 5k–10k | 1,167 | 179 (15.3%) | 143 (12.3%) | 174 | 78 | 101 | 65 |
| 10k–20k | 169 | 18 (10.7%) | 51 (30.2%) | 36 | 13 | 5 | 38 |
| 20k+ | 491 | 116 (23.6%) | 282 (57.4%) | 265 | 107 | 9 | 175 |
| MISSING | 8,726 | 1,256 (14.4%) | 1,099 (12.6%) | 1,100 | 566 | 690 | 533 |
| 合计 | 10,658 | 1,584 | 1,584 | 1,584 | 767 | 817 | 817 |

被拒绝的人里高收入的占比：A-Score 20k+ 占 7.3%（10k+ 占 8.5%）；Model C 含收入 20k+ 占 17.8%（10k+ 占 21.0%）；不含收入 20k+ 占 16.7%（10k+ 占 19.0%）。

### 4.2 这张表怎么读

三种打分方式拒绝的总人数都是 1,584，区别只在于各自拒绝的是哪些人。

| 列 | 含义 |
| --- | --- |
| 收入档 | 按 `aecb_last_reported_income`（月收入）分组；MISSING 表示没有收入数据 |
| 申请人 | 这一档一共有多少人 |
| A-Score 拒绝 | 现行 A-Score 实际拒绝的人数，括号里是占本档人数的比例 |
| Model C 含收入拒绝 | 含收入的 Model C 会拒绝的人数和比例 |
| 不含收入拒绝 | 不含收入的 Model C 会拒绝的人数，单独列出作参考 |
| 两者都拒 | A-Score 和含收入 Model C **都**拒绝的人数 |
| 只有 A-Score 拒 | A-Score 拒绝了，但含收入 Model C 会批准的人数 |
| 只有 Model C 拒 | A-Score 批准了，但含收入 Model C 会拒绝的人数 |

最后三列只比较 A-Score 和含收入 Model C。关系：A-Score 拒绝 = 两者都拒 + 只有 A-Score 拒；Model C 含收入拒绝 = 两者都拒 + 只有 Model C 拒。

以 20k+ 为例：491 位申请人中，A-Score 拒绝 116 人（23.6%），含收入 Model C 会拒绝 282 人（57.4%），多拒 166 人。重叠 107 人；只被 A-Score 拒的 9 人（116 = 107 + 9）；只被 Model C 拒的 175 人（282 = 107 + 175），这 175 人现在被 A-Score 批准，换成 Model C 后会被拒绝。不含收入模型会拒绝 265 人，只比含收入模型少 17 人，所以这 175 人被拒主要是其他特征造成的，不是收入特征本身。

### 4.3 要点

1. 拒绝人数相同时，Model C 会把拒绝从低收入和收入缺失人群移到高收入人群：20k+ 拒绝比例从 23.6% 升到 57.4%，10k–20k 从 10.7% 升到 30.2%。
2. 在 <5k、5k–10k 和 MISSING 三档，Model C 拒绝的人比 A-Score 少。
3. 两个系统看法差别很大：1,584 个被拒的人里，只有 767 人两边都拒，另外 817 人意见相反。
4. 收入特征本身作用很小：含收入和不含收入模型在每一档的拒绝人数都很接近（20k+ 多 17 人，10k–20k 多 15 人）。
5. 这个窗口里 82% 的申请人没有收入数据（8,726/10,658）。
6. 如果用全量 35% 批准率对应的切分点（PD 0.0555），Model C 在这个窗口会拒绝 6,815 人（63.9%），远多于 A-Score，所以这里用"拒绝人数相同"的口径。
7. 没有结果，无法判断被 Model C 多拒的 175 个高收入申请人是否真的风险更高；要回答需要用较早、有结果的时期（例如 2025 上半年 OOT）。

## 5. 局限

* 52.5% 的申请人（最近 3 个月为 82%）没有收入数据，收入特征对他们不起作用。
* 结果只来自过去被批准的客户，过去的审批筛选可能解释部分规律。
* DEV 期的分数是样本内分数，已在分析二中排除；分析一的模拟坏账率包含 DEV 期，会偏乐观。
* 模拟没有剔除政策拒绝。
* 结果按 `crn` 关联，不是逐条申请精确匹配；`crn` 为空的申请人没有结果。
* 很多格子坏账少于 30，只能作为迹象，不能作为结论。
* 2026 年的申请还没有结果。

---

以下第 6 至 9 节为 2026-12-25 追加的内容：去掉全部三个收入相关特征的对比模型，以及基于三个模型的分析。分析数字在临时会话中计算；第 6 节的模型和分数表是正式写入的新输出。

## 6. 去掉全部收入相关特征的 Model C（s11c）

**提问：** 用 Model C 的超参数，去掉所有收入相关特征（`aecb_last_reported_income`、`aecb_revolving_balance_to_income`、`aecb_total_payment_to_income`），像之前一样给所有申请人打分，保存 PD 和分数供后续分析。（用户确认："ok, i am fine with your suggestion, lets do it"）

### 6.1 做法

* Notebook：`src/s11c_no_income_all_model`。只做对比，不用于部署。
* 去掉三个收入特征及其特殊值标记列，20 → 17 个特征，其余特征顺序和单调约束不变。
* 沿用 Model C 保存的超参数（trial 4），各折 1,014 轮，最终模型 1,115 棵树；DEV GOOD+BAD（10,689 条，坏账 1,009），同样的 5 折，lightgbm 4.7.0。没有读取 OOT 结果。
* 复现检查：用同样的折重训含收入模型，袋外 AUC 0.745656，与保存结果完全一致。
* Platt 校准只用新模型自己的袋外预测：a = −0.2160，b = 0.8882；校准后袋外平均 PD 0.0944，等于开发样本坏账率。
* 打分：键和去重规则与 s11a/s11b 相同，128,732 行 → 125,260 行；`is_dev_train` 为 true 的 10,117 行。校准后 PD 0.0060–0.9113（平均 0.1316），分数 446–661。
* 运行方式：工具无法直接在 notebook 中运行，在独立会话里逐格执行了 notebook 导出的源码，notebook 本身没有运行结果。配置哈希 `72c8de0f8b3b`（s11a 运行时为 `9a7ea32f07b0`，中间 `config.yaml` 有改动）。

### 6.2 袋外 AUC

| 折 | 含收入 | 只去掉收入 (s11a) | 去掉全部三个收入特征 | 和含收入相比 |
| --- | --- | --- | --- | --- |
| 0 | 0.7385 | 0.7372 | 0.7269 | −0.0117 |
| 1 | 0.7711 | 0.7682 | 0.7505 | −0.0206 |
| 2 | 0.7233 | 0.7249 | 0.7133 | −0.0100 |
| 3 | 0.7328 | 0.7347 | 0.7250 | −0.0078 |
| 4 | 0.7654 | 0.7587 | 0.7456 | −0.0198 |
| 合计 | 0.7457 | 0.7444 | 0.7320 | −0.0137 |

只去掉收入本身 AUC 降 0.0012；三个都去掉降 0.0137，五折都在降。收入的预测作用主要来自两个比率特征。

### 6.3 输出

* 表 `mis_automation.datascience_pbg.acard_applicant_scores_no_income_all`：125,260 行；列 `application_id`、`crn`、`pd_raw_no_income_all`、`pd_cal_no_income_all`、`score_no_income_all`、`is_dev_train`、`model_version`、`scored_at`。键与含收入表一一对应。
* 文件夹 `/Volumes/mis_automation/datascience_pbg/pbg_cc_ascore/output/exp_no_income_all/`：`models/lgbm_no_income_all.txt`、`calibration/platt_no_income_all.json`、`oof_predictions.parquet`、`auc_comparison.csv`、`model_info.json`、`run_summary.json`。
* 8 项检查全部通过：三个收入特征不在模型中；行数等于申请人数、键唯一；键与含收入表一致；PD 在 0–1 之间无缺失；锁定的 `v1.0.1_nofts`（597 个文件）和 `exp_no_income` 均未改动；复现 AUC 差在 0.001 以内。

## 7. 分析四：三个模型按收入档的批准、拒绝和坏账率（总体和每半年）

**提问：** can we just run the code and based on the difference score to see the impact of the income, i.e., how many rejected have high, lower, different income band, and for each income band, how many are rejected, approved, and bad rate for each, it is only for model c with income, without income, and without all income related features, also give me the result overall and per half year etc.

### 7.1 口径

* 每个模型都批准全部申请人中分数最好的 35%（43,841 人）。PD 切分点：含收入 0.0555，只去掉收入 0.0554，去掉全部 0.0585。
* 和分析一不同：模拟坏账率**不含 DEV 期**（DEV 期分数是样本内，会偏乐观），只用 OOT 和 FWD 期有结果的人，所以每格样本更小。
* 标记：批准和拒绝人数中"实际"为 OBSERVED，三个模型为 SIMULATED。

### 7.2 按收入档汇总

| 收入档 | 申请人 | 实际批准 | 实际拒绝 | 实际坏账率 | 含收入：批准 / 拒绝 | 只去掉收入：批准 / 拒绝 | 去掉全部：批准 / 拒绝 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| <5k | 1,205 | 386 | 681 | 4.0% (6/149) | 557 / 648 | 519 / 686 | 439 / 766 |
| 5k–10k | 44,216 | 16,838 | 21,302 | 9.2% (788/8,599) | 14,287 / 29,929 | 13,423 / 30,793 | 14,486 / 29,730 |
| 10k–20k | 8,201 | 2,672 | 4,028 | 17.3% (234/1,356) | 1,434 / 6,767 | 1,678 / 6,523 | 2,379 / 5,822 |
| 20k+ | 5,828 | 1,750 | 3,420 | 9.9% (73/738) | 898 / 4,930 | 991 / 4,837 | 1,794 / 4,034 |
| MISSING | 65,810 | 23,480 | 35,205 | 7.8% (583/7,499) | 26,665 / 39,145 | 27,230 / 38,580 | 24,743 / 41,067 |
| 合计 | 125,260 | 45,126 | 64,636 | 9.2% (1,684/18,341) | 43,841 / 81,419 | 43,841 / 81,419 | 43,841 / 81,419 |

### 7.3 模拟批准人群的坏账率（不含 DEV 期，坏账/已知结果）

| 收入档 | 含收入 | 只去掉收入 | 去掉全部 |
| --- | --- | --- | --- |
| <5k | 0.0% (0/35) | 0.0% (0/33) | 0.0% (0/30) |
| 5k–10k | 2.9% (52/1,787) | 3.0% (52/1,724) | 3.1% (58/1,848) |
| 10k–20k | 3.6% (6/166) | 3.3% (6/184) | 6.8% (18/264) |
| 20k+ | 1.1% (1/92) | 1.0% (1/104) | 3.2% (5/157) |
| MISSING | 3.9% (70/1,795) | 3.9% (71/1,841) | 3.7% (61/1,652) |
| 合计 | 3.3% (129/3,875) | 3.3% (130/3,886) | 3.6% (142/3,951) |

### 7.4 和含收入模型相比，决定改变的人（人数 [已知结果, 坏账]）

| 收入档 | 只有含收入批准（vs 只去掉收入） | 只有"只去掉收入"批准 | 只有含收入批准（vs 去掉全部） | 只有"去掉全部"批准 |
| --- | --- | --- | --- | --- |
| <5k | 42 [2, 0] | 4 [0, 0] | 127 [6, 0] | 9 [1, 0] |
| 5k–10k | 1,216 [118, 3] | 352 [55, 3] | 1,796 [178, 5] | 1,995 [239, 11] |
| 10k–20k | 33 [4, 0] | 277 [22, 0] | 32 [3, 0] | 977 [101, 12] |
| 20k+ | 43 [1, 0] | 136 [13, 0] | 19 [2, 0] | 915 [67, 4] |
| MISSING | 299 [15, 0] | 864 [61, 1] | 2,324 [165, 9] | 402 [22, 0] |
| 合计 | 1,633 [140, 3] | 1,633 [151, 4] | 4,298 [354, 14] | 4,298 [430, 27] |

### 7.5 按半年

| 半年 | 申请人 | 实际批准 | 实际拒绝 | 实际坏账率 | 含收入批准 | 只去掉收入批准 | 去掉全部批准 | 不含 DEV 的坏账率（三个模型依次） |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2022H1 | 1,460 | 991 | 213 | 1.4% | 567 | 559 | 575 | 0/34、0/32、0/36 |
| 2022H2 | 2,441 | 1,582 | 62 | 7.1% | 970 | 954 | 980 | DEV 期 |
| 2023H1 | 5,766 | 3,020 | 1,000 | 14.0% | 1,792 | 1,785 | 1,834 | DEV 期 |
| 2023H2 | 8,941 | 3,642 | 3,038 | 9.7% | 2,772 | 2,749 | 2,915 | DEV 期 |
| 2024H1 | 9,238 | 3,271 | 3,942 | 9.2% | 2,775 | 2,744 | 2,841 | DEV 期 |
| 2024H2 | 13,458 | 5,144 | 6,379 | 7.5% | 4,147 | 4,178 | 4,208 | 约 0/13 |
| 2025H1 | 20,077 | 7,762 | 10,339 | 8.7% | 7,150 | 7,176 | 7,294 | 2.9%、3.0%、3.2% |
| 2025H2 | 22,919 | 7,523 | 13,702 | 9.0% | 8,520 | 8,459 | 8,466 | 3.9%、3.9%、4.1% |
| 2026H1 | 23,994 | 6,579 | 15,531 | 无结果 | 9,040 | 9,059 | 8,737 | 无结果 |
| 2026H2 | 16,966 | 5,612 | 10,430 | 无结果 | 6,108 | 6,178 | 5,991 | 无结果 |

和含收入模型相比，"去掉全部"每个半年改变 43 到 897 人的决定。能看出坏账差别的只有 2025 年：2025H1 只被"去掉全部"批准的人 249 个有结果、坏账 14，只被含收入批准的人 196 个有结果、坏账 6；2025H2 分别为 175 个、坏账 13 和 153 个、坏账 8。

### 7.6 要点

1. 只去掉收入本身影响很小：改变决定的 1,633 人，两边坏账都只有 3 到 4 个。
2. 三个都去掉影响大得多：4,298 人换了决定；20k+ 批准从 898 增到 1,794，10k–20k 从 1,434 增到 2,379；收入缺失少批 1,922 人，<5k 少批 118 人，5k–10k 多批 199 人。
3. "去掉全部"新批准的人坏账看起来更高：6.3%（27/430）对被换掉的人 4.0%（14/354）；10k–20k 档 101 个有结果的人中坏账 12 个（11.9%）。三个模型批准人群的坏账率依次为 3.3%、3.3%、3.6%。
4. 坏账数都低于 30，只是"收入比率特征帮助避开了 10k–20k 高风险申请人"的迹象，不是定论；方向与 AUC 下降 0.0137 一致。
5. 坏账结果只来自过去被批准的人，只有 2025 年有足够的不含 DEV 样本，2026 年还没有结果。

## 8. 分析五：哪个模型坏账率更低、分数段内高收入是否更高风险、30% 批准率的影响

**提问：** which model is better to have overall less bad rate, and on each score band, will the high income has more bad rate, given if 30% approve rate, how it will impact on the bad rate for the approved population, 把这些整理成 notebook 和 Excel

口径：只用开发期以外、有已知结果的已批准申请人，共 8,231 人，坏账 721 人。（notebook 和 Excel 尚未生成：输出位置待用户确认。）

### 8.1 哪个模型坏账率更低

| 比较方式 | 含收入 | 只去掉收入 | 去掉全部 |
| --- | --- | --- | --- |
| AUC：开发期以外 | 0.7396 | 0.7369 | 0.7360 |
| AUC：只看 OOT | 0.7447 | 0.7405 | 0.7385 |
| 按全部申请人设切分点，批准 30% | 3.10% (104/3,357) | 3.08% (103/3,341) | 3.16% (109/3,453) |
| 同上，批准 35% | 3.33% (129/3,875) | 3.35% (130/3,886) | 3.59% (142/3,951) |
| 同上，批准 40% | 3.63% (158/4,352) | 3.68% (161/4,375) | 3.87% (173/4,465) |
| 只在这 8,231 人里排序，批准 30% | 2.59% (64/2,469) | 2.59% | 2.59% |
| 同上，批准 35% | 2.88% (83/2,881) | 2.99% | 2.78% |

* 含收入模型 AUC 最高；在实际审批口径（按全部申请人设切分点）下坏账率最低或接近最低；"去掉全部"在每个批准率下都最高，比含收入高 0.06 到 0.26 个百分点。
* 所有差别都在误差范围内：批准 30% 时三两相比的坏账率差为 0，95% bootstrap 置信区间约 ±0.3 到 ±0.5 个百分点。只在已知结果的人里排序时，35% 下"去掉全部"反而略低，方向相反，也说明差别很小。

### 8.2 同一分数段内，高收入的坏账率是否更高

按"去掉全部"模型的分数分五等份（该模型看不到任何收入信息）。* 表示坏账少于 30。

| 分数段 | 5k–10k | 10k–20k | 20k+ | MISSING |
| --- | --- | --- | --- | --- |
| Q1 最好 | 1.5% (11/711)* | 3.3% (4/122)* | 1.3% (1/79)* | 2.1% (15/723)* |
| Q2 | 4.2% (35/825) | 7.8% (8/102)* | 3.3% (2/60)* | 3.6% (23/646)* |
| Q3 | 5.0% (39/775) | 16.3% (15/92)* | 9.8% (6/61)* | 7.4% (52/707) |
| Q4 | 9.1% (73/805) | 13.2% (15/114)* | 13.0% (7/54)* | 9.6% (64/664) |
| Q5 最差 | 20.1% (170/844) | 24.9% (43/173) | 19.6% (19/97)* | 22.4% (117/522) |

* 10k–20k：五个分数段的坏账率都高于 5k–10k，Q3 差距最大（16.3% 对 5.0%）。只有 Q5 坏账达到 30，单格都是小样本，但五段方向一致：没有收入信息时，模型低估了这一档的风险。
* 20k+：没有一致规律，Q3、Q4 偏高，Q1、Q5 持平或更低，样本都太小。
* 对照分析二：用含收入模型分段时，10k–20k 与 5k–10k 的差距明显缩小（Q4 为 10.0% 对 9.6%），说明收入相关特征修正的主要就是 10k–20k。

### 8.3 批准率降到 30% 的影响（按全部 125,260 位申请人设切分点）

| 模型 | 35% 时 | 30% 时 | 变化 | 30% 的 PD 切分点 |
| --- | --- | --- | --- | --- |
| 含收入 | 3.33% | 3.10% | −0.23 个百分点 | 0.0486 |
| 只去掉收入 | 3.35% | 3.08% | −0.27 个百分点 | 0.0485 |
| 去掉全部 | 3.59% | 3.16% | −0.43 个百分点 | 0.0516 |

批准率越低，三个模型差距越小。过去实际批准人群坏账率 8.8%，但那是过去的审批规则选出的人群，且模拟没有剔除政策拒绝，不能直接比较。

## 9. 分析六：最近 3 个月，三个 Model C 与 A-Score 拒绝的人和收入档

**提问：** can you look at the last 3 months, how the model with income will reject, among them how many are high income, compare do the current a score rejected, how many of them are high income, and for high income, how many are rejected by model c with income and a score,

### 9.1 口径

时间 2026-08-12 到 2026-11-11，有 A-Score 拒绝标记的申请人 10,658 位，A-Score 拒绝 1,584 人；三个 Model C 也各拒风险最高的 1,584 人。这几个月没有还款结果，只比较拒绝了谁。

### 9.2 按收入档：拒绝人数和占本档比例

| 收入档 | 申请人 | A-Score | 含收入 | 只去掉收入 | 去掉全部三个收入特征 |
| --- | --- | --- | --- | --- | --- |
| <5k | 105 | 15 (14.3%) | 9 (8.6%) | 9 (8.6%) | 13 (12.4%) |
| 5k–10k | 1,167 | 179 (15.3%) | 143 (12.3%) | 174 (14.9%) | 152 (13.0%) |
| 10k–20k | 169 | 18 (10.7%) | 51 (30.2%) | 36 (21.3%) | 30 (17.8%) |
| 20k+ | 491 | 116 (23.6%) | 282 (57.4%) | 265 (54.0%) | 157 (32.0%) |
| MISSING | 8,726 | 1,256 (14.4%) | 1,099 (12.6%) | 1,100 (12.6%) | 1,232 (14.1%) |
| 合计 | 10,658 | 1,584 | 1,584 | 1,584 | 1,584 |

### 9.3 被拒的人里高收入占多少

| 模型 | 20k+ 占比 | 10k 以上占比 | 收入缺失占比 |
| --- | --- | --- | --- |
| A-Score | 7.3% | 8.5% | 79.3% |
| 含收入 | 17.8% | 21.0% | 69.4% |
| 只去掉收入 | 16.7% | 19.0% | 69.4% |
| 去掉全部 | 9.9% | 11.8% | 77.8% |

### 9.4 和 A-Score 的重叠（"只有 A 拒"指 A-Score 拒、Model C 批；"只有 C 拒"相反）

| 收入档 | 含收入：两者都拒 | 含收入：只有 A 拒 | 含收入：只有 C 拒 | 去掉全部：两者都拒 | 去掉全部：只有 A 拒 | 去掉全部：只有 C 拒 |
| --- | --- | --- | --- | --- | --- | --- |
| <5k | 3 | 12 | 6 | 6 | 9 | 7 |
| 5k–10k | 78 | 101 | 65 | 86 | 93 | 66 |
| 10k–20k | 13 | 5 | 38 | 10 | 8 | 20 |
| 20k+ | 107 | 9 | 175 | 77 | 39 | 80 |
| MISSING | 566 | 690 | 533 | 609 | 647 | 623 |
| 合计 | 767 | 817 | 817 | 788 | 796 | 796 |

### 9.5 20k+ 的 491 位高收入申请人分别被谁拒绝

| A-Score | 含收入 | 去掉全部 | 人数 |
| --- | --- | --- | --- |
| 拒 | 拒 | 拒 | 77 |
| 拒 | 拒 | 批 | 30 |
| 拒 | 批 | 批 | 9 |
| 批 | 拒 | 拒 | 80 |
| 批 | 拒 | 批 | 95 |
| 批 | 批 | 批 | 200 |

A-Score 拒 116 人，含收入模型拒 282 人，去掉全部的模型拒 157 人；没有人只被"去掉全部"拒绝。

### 9.6 要点

1. 只去掉收入本身几乎没有变化：20k+ 拒绝从 282 降到 265。
2. 两个比率特征（`aecb_revolving_balance_to_income`、`aecb_total_payment_to_income`）才是高收入被多拒的主要原因：三个都去掉后 20k+ 拒绝从 282 降到 157（57.4% → 32.0%），10k–20k 从 51 降到 30。
3. 可能的原因（未验证）：`aecb_total_payment_to_income` 的单调约束是 −1，比率越低风险越高；高收入的人这个比率自然偏低，容易被扣分。
4. 去掉全部后仍比 A-Score 严：20k+ 拒绝比例 32.0% 对 23.6%。
5. 去掉全部的模型和 A-Score 看法更接近：被拒的人中收入缺失占 77.8%（A-Score 79.3%）；和 A-Score 都拒的 788 人（含收入模型 767 人）。
6. 这几个月没有还款结果，无法判断谁对。第 7 节有结果期间的迹象：去掉全部后新批准的 10k–20k 申请人坏账较高（101 个有结果、坏账 12 个），样本太小，不能下结论。

### 9.7 第 6–9 节补充局限

* 第 7、8 节的模拟坏账率不含 DEV 期，与第 2 节（分析一，含 DEV 期）口径不同，数字不能直接对比。
* "去掉全部"模型是对比模型，未登记、未锁定，只用 DEV 训练，读 OOT 结果不会泄漏。
* 所有模拟都没有剔除政策拒绝。
