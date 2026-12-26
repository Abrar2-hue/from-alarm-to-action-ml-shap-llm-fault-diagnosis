# Stage 1: Research Gap and Feasibility Analysis

**Project:** ML + XAI + LLM decision support for predictive maintenance (course project → AIIE 2026 submission)
**Prepared:** 19 October 2026 · **Status:** Draft for team decision. No code has been written, no models trained, no paper text drafted.

**Inputs reviewed in full**
1. `Conference_Requirement.md` (the brief)
2. `View of Cost-Sensitive and Explainable Machine Learning for Predictive Maintenance Decision Support in Industry 4.0.pdf`: Balcioglu, Y. S. (2026), *Journal of Information-Based Decision Making*, 1(1), 69–87, all 19 pages (journal pp. 69–87). The PDF has no text layer, so each page was rendered and read as an image.
3. `ai4i2020.csv`: inspected directly with a throw-away pandas audit (read-only; nothing was added to the project).

**Evidence labels used throughout**

| Label | Meaning |
|---|---|
| **[Paper p.X]** | Verified in the supplied paper (journal page number) |
| **[Data]** | Verified by inspecting `ai4i2020.csv` |
| **[UCI]** | Verified on the official UCI dataset page |
| **[Lit]** | From external literature (see reference list in §D.3); peer-reviewed vs preprint is marked |
| **[Inference]** | Our reasoning from the evidence; not stated by the authors |
| **[Recommendation]** | Proposed by us; to be decided by the team |

---

## A. Executive assessment

**The supplied paper.** Balcioglu (2026) is a rigorous, cost-sensitive *and explainable* PdM study on AI4I 2020:
- 11 classifiers with formal statistical tests.
- Resampling shown to hurt.
- Calibration plus a cost-optimal threshold cutting expected cost by 37.2% relative to the 0.5 threshold.
- SHAP explanations checked against the dataset's failure physics.

It uses no LLM, no RAG, and no automated maintenance recommendation beyond "inspect / don't inspect".

**Our initial hypothesis.** *"It predicts failures without explaining why"* is **not supported**: the paper explains alarms with global and local SHAP. A narrower gap **is** supported:
1. **The prediction is binary**, so the action is always a generic inspection. The author lists mechanism-level prediction "to recommend a specific intervention" as future work (pp.85–86).
2. **Explanation correctness is asserted, not measured** per alarm.
3. **There is no natural-language decision support**, and no evidence on whether such support can be trusted.

**The dataset.** AI4I 2020 is synthetic. Three of its five failure labels are **exact deterministic functions** of the process variables: we verified zero mismatches for HDF, PWF and OSF. That gives a **ground-truth mechanism for 287 of 339 failures**. This is unusually valuable: it lets us *automatically* score whether an explanation, SHAP or LLM text, names the right mechanism.

The data is also **time-ordered**: temperatures are random walks and there are 120 tool-life cycles. The paper's random split ignores this. On the other hand, there are **no maintenance records, actions, costs or outcomes**. So recommendations can only be judged for *appropriateness*, not real-world effectiveness, and true early warning is possible only for wear- and temperature-driven mechanisms.

**The literature.** An ML → SHAP → LLM recommendation pipeline on AI4I already appears in a 2026 preprint (Hosseini, Rožanec & Mladenić). LLM maintenance-advice studies evaluate with rubrics, experts or examples. We found **no study scoring LLM maintenance explanations against both the model's evidence and an independent ground-truth mechanism**, with grounding ablations, a template baseline, an evidence-perturbation test and consistency analysis.

**Recommendation.** Pursue **"verifiable, mechanism-aware LLM maintenance reports"** (§E.1). The contribution is the **evaluation and verification design**, not the use of an LLM. The LLM never makes the prediction or the decision.

| Dimension | Assessment |
|---|---|
| Technical feasibility | **High.** CPU-only ML and XAI; LLM generation on a Colab GPU (open-weight model); all inputs available |
| Data suitability | High for *will it fail (per process)* and *why* and *how reliable*; **partial** for *what to do* (no action data) and look-ahead |
| Novelty | **Moderate, evaluation-centric.** Contingent on reading the Hosseini et al. full text |
| Conference fit | Topic fits AI + IoT for engineering; **official AIIE 2026 requirements not found online.** Needed from the instructor |
| Main risks | Synthetic data (external validity); "LLM wrapper" perception; overlap with unseen work |

**Decisions (21 Oct 2026):** primary direction adopted; open-weight LLM via Hugging Face on Colab GPU; no human evaluation; core scope + temporally blocked validation. See §K.0. **Still open:** the AIIE 2026 CFP and the competitor's full text (§K.1). Neither blocks Stage 2.

---

## B. Analysis of the existing paper

### B.1 Bibliographic facts
- Balcioglu, Y. S., Dogus University, Istanbul. *Journal of Information-Based Decision Making* (ISSN 2838-1750), Vol. 1, Issue 1, pp. 69–87. Received 8 May 2026, accepted 4 Sep 2026, online 6 Sep 2026. CC BY 4.0. **[Paper p.69]** No DOI appears in the supplied PDF, so it needs to be verified before we cite it.
- Single author; inaugural issue of a new journal. **[Paper p.69]**

### B.2 Problem and motivation
The paper identifies three recurring difficulties in predictive-maintenance (PdM) classification papers **[Paper p.70]**:
1. **Class imbalance**, which is usually handled with SMOTE-type resampling without testing whether it helps.
2. **Evaluation**: accuracy and ROC-AUC flatter models at 3.4% prevalence, so PR-AUC and MCC are preferred.
3. **Gap between a probability and a maintenance action**: thresholds of 0.5 ignore asymmetric costs, uncalibrated probabilities break cost-optimal thresholds, and "an alarm that a maintenance engineer cannot interrogate will not be trusted".

**The claimed gap** is not a lack of accurate classifiers. It is the absence of *one* protocol that jointly evaluates model selection, imbalance treatment, calibration, thresholding **and explanation**. **[Paper pp.70–71]**

### B.3 Objectives (stated) [Paper p.71]
1. Find the best classifier family under a precision-sensitive metric, using formal statistical tests.
2. Quantify the marginal contribution of seven resampling schemes.
3. Measure the operational gain from probability calibration and decision-theoretic thresholding.
4. Test whether SHAP-recovered model logic is consistent with the benchmark's documented failure physics, so that it is "defensible to an engineer".

### B.4 Dataset handling
- AI4I 2020 (Matzka), 10,000 × 14, 339 failures (3.39%, ~28:1). **[Paper p.71, Table 1]**
- UDI and Product ID are removed. The five failure-mode flags (TWF, HDF, PWF, OSF, RNF) are **removed from predictors as leakage** but "retained only for the consistency audit … and for the interpretation of the explanations". **[Paper p.71]**
- 27 records where the failure label disagrees with the mode flags are kept as irreducible label noise. **[Paper pp.71–72]**
- No missing values and no duplicates. **[Paper p.71]**

### B.5 Feature engineering [Paper p.72, Table 2]
Four physics-informed descriptors: **TempDiff** = T_process − T_air (HDF), **Power** = τ·2πn/60 (PWF), **Strain** = wear·τ (OSF), **WearSpeed** = n·wear/1000 (TWF). Type is encoded ordinally (L=0, M=1, H=2). That gives 10 predictors in total.

### B.6 Experimental setup
- **Split:** one stratified random 80/20 split (8,000 rows with 271 failures / 2,000 rows with 68 failures), seed 42. All tuning, calibration and threshold selection use the training partition only. **[Paper p.72]**
- **Models (11):** LR, Gaussian NB, kNN, RBF-SVM, MLP, decision tree, RF, Extra Trees, gradient boosting (GB), XGBoost, LightGBM. Class weights are used where supported, plus XGBoost `scale_pos_weight` = 28.52. **[Paper p.72]**
- **Screening:** 10-fold stratified CV; PR-AUC (average precision) is the primary criterion. Friedman + Holm-corrected Wilcoxon tests. **[Paper pp.72, 75]**
- **Tuning:** randomized search over 30 GB configurations, 5-fold CV. **[Paper p.73, Table 3]**
- **Imbalance:** 7 resampling schemes applied inside the CV folds only. **[Paper p.74]**
- **Calibration:** Platt vs isotonic, with Brier score and reliability diagrams. **[Paper p.74]**
- **Cost layer:** E[C(t)] = C_FP·FP + C_FN·FN with C_FP = 250 and C_FN = 5,000, so t* = C_FP/(C_FP+C_FN) = 0.0476. Sensitivity is reported for ratios from 1:2 to 1:100. **[Paper p.74, Eqs. 7–8]**
- **XAI:** exact TreeSHAP (global + local), permutation importance (20 repetitions) and impurity gain. **[Paper p.74]**
- **Reproducibility:** Python 3.12, scikit-learn 1.8.0, XGBoost 3.4.1, LightGBM 4.7.0, imbalanced-learn 0.14.2, SHAP 0.52.0, seed 42. **[Paper p.75]** *There is no code- or data-availability statement or repository link anywhere in the paper.* **[Paper pp.69–87]**

### B.7 Principal results
| Finding | Value | Source |
|---|---|---|
| Best CV model | GB, PR-AUC 0.9145 ± 0.036 | Table 5, p.77 |
| GB vs RF / LightGBM | Not significant after Holm correction (p = 0.084 / 0.055) | Table 6, p.78 |
| Hold-out GB | PR-AUC 0.8987, MCC 0.8879, recall 0.794 | Table 9, p.80 |
| Resampling | All 7 schemes *lower* PR-AUC; precision collapses (0.959 → as low as 0.321) | Table 7, p.79 |
| Physics features | Raw signals 0.8080 → raw+derived 0.9025 PR-AUC | Table 8, p.79 |
| Tuning | No measurable benefit | p.79 |
| Isotonic calibration | Brier 0.00726 → 0.00654 | Table 10, p.81 |
| Cost-optimal policy | 44,250 vs 70,500 at t = 0.5 (−37.2%) vs 340,000 run-to-failure (−87.0%) | Table 11, p.81 |
| Cost-ratio sensitivity | Default threshold is near-optimal below ≈ 1:5 | Table 12, p.82 |
| SHAP global ranking | Tool wear, rotational speed, TempDiff, torque | Fig. 8, p.83; abstract |
| Attribution disagreement | SHAP vs permutation vs gain rank features differently because of correlated features | p.82, Fig. 8 |
| Local case | One HDF case (p̂ = 0.901): TempDiff +4.6 and RotSpeed +3.8 log-odds; author concludes "cooling or ventilation intervention rather than a tool change" | Fig. 10(b), p.84 |

### B.8 Does the paper explain *why* failures are predicted?
**Yes, which means our initial hypothesis is not supported as stated.** The paper:
- Uses SHAP for both **global** explanations (Figs. 8, 9a) and **local, per-alarm** explanations (Fig. 10b). **[Paper pp.82–84]**
- Shows that SHAP recovers the torque × speed (power) interaction, the overstrain product and the heat-dissipation condition. **[Paper pp.83, 85]**
- Explicitly frames explanation as "engineer-facing justification of individual alarms" (abstract, p.69) and translates one case into a corrective-action suggestion (p.84).

The original dataset paper (Matzka, 2020, AI4I conference, IEEE) is itself titled *"Explainable Artificial Intelligence for Predictive Maintenance Applications"* **[UCI; Paper ref. 4]**. On this dataset, "adding explanations" is therefore not a gap.

### B.9 Does it use LLMs, RAG or automated maintenance recommendations?
- **LLMs:** No. **RAG:** No. **[Paper pp.69–87]**
- **Recommendations:** Only a binary *inspect / don't inspect* decision driven by the cost threshold. The mechanism-specific action ("cooling rather than tool change") appears only in the author's hand-written interpretation of a **single** illustrative case (p.84). It is not generated, not systematic, and not evaluated.

### B.10 Limitations explicitly acknowledged by the author [Paper pp.85–86]
1. The benchmark is **synthetic**, so its results are an upper bound for field data.
2. Observations are treated as **independent snapshots**. A temporal formulation "predicting failure within a horizon" with **blocked rather than random splitting** would be closer to deployment.
3. **Cost parameters are illustrative**; plant-specific costing is needed.
4. The analysis is **static**: no concept drift, and no monitoring of calibration or **attribution stability** over time.
5. **Future work:** temporal formulations, field data, and "**multi-class prediction of the failure mechanism itself, which would allow the decision layer to recommend a specific intervention rather than an undifferentiated inspection**" (pp.85–86).

### B.11 Additional limitations supported by evidence [Inference]
| # | Limitation | Evidence |
|---|---|---|
| L1 | **Explanation validity is asserted, not measured at instance level.** The mode flags were kept "for interpretation" (p.71), but the paper never reports *how often* a local attribution points to the true mechanism. The evidence is global plots plus one case. | pp.71, 82–85 |
| L2 | **Binary output means an undifferentiated action.** The decision layer cannot say *what* to do. The author concedes this. | pp.85–86 |
| L3 | **Explanations are delivered as SHAP plots in log-odds.** No natural-language output, and no evaluation of whether planners understand or act on them. | Figs. 8–10 |
| L4 | **Correlated-feature attribution instability.** Three importance methods disagree (p.82; Power–Torque ρ = 0.98, Fig. 4). Per-feature explanations are therefore method-dependent; no grouping or stabilization is proposed. | p.82, Fig. 4 |
| L5 | **The random split ignores real temporal structure in the data.** Our audit shows the rows are time-ordered (§C.4). The author notes the snapshot assumption but does not test its effect. | p.72; [Data] |
| L6 | **Single split, single seed, and no confidence intervals on hold-out metrics.** There are only 68 test failures. For example, recall 54/68 = 0.794 has a 95% Wilson CI of roughly [0.68, 0.87]. | Table 9 |
| L7 | **The cost model omits true-positive costs** (inspection and repair of genuine alarms) and mechanism-specific costs. | Eq. 7, p.74 |
| L8 | **Minor reporting inconsistencies.** Table 11's default-threshold row lists FP = 0 / precision 1.000 (the *untuned* GB in Table 9), but its cost of 70,500 = 2×250 + 14×5,000 implies FP = 2. That matches the *tuned* GB, Fig. 7(b) and Table 12. Table 10's "uncalibrated" PR-AUC 0.8941 is the tuned model's value, not 0.8987. The text gives ρ(torque, speed) = −0.87 (p.76), but Fig. 4 shows −0.92. | pp.76–82 |
| L9 | **No code release** even though the paper claims "exactly reproducible" results. | p.75 |

> **Implication for us:** L8 and L9 do not overturn the paper's conclusions. They do mean we should **re-run the baseline ourselves** rather than copy its numbers, and report that replication.

---

## C. Dataset audit (`ai4i2020.csv`)

### C.1 Structure [Data]
- **10,000 rows × 14 columns. No missing values. No duplicate rows**, even when UDI and Product ID are ignored.
- **UDI** runs 1…10,000 consecutively. **Product ID** is unique for every row (10,000 distinct values), and its first letter always equals `Type`. There is **no machine or equipment identifier**: each row is one machining process on one product.

| Column | Type | Observed range / values | Meaning and verified behaviour |
|---|---|---|---|
| UDI | int | 1–10,000 | Row index, which **is the process order** (see C.4). Not a predictor; usable for temporal splits |
| Product ID | str | 10,000 unique | Product serial with quality prefix. Not an equipment ID |
| Type | cat | L 6,000 · M 2,997 · H 1,003 | Product quality variant. Sets tool-wear increment (2/3/5 min) and OSF limit |
| Air temperature [K] | float | 295.3–304.5 (μ 300.0, σ 2.0) | Random walk (lag-1 autocorrelation 0.999) |
| Process temperature [K] | float | 305.7–313.8 (μ 310.0, σ 1.48) | Random walk (lag-1 0.999) |
| Rotational speed [rpm] | int | 1,168–2,886 (μ 1,539, σ 179) | Independent per row (lag-1 0.008) |
| Torque [Nm] | float | 3.8–76.6 (μ 40.0, σ 9.97) | Independent per row (lag-1 0.005) |
| Tool wear [min] | int | 0–253 | Increases by exactly 2/3/5 min per process (L/M/H); 119 resets give **120 tool life cycles** |
| Machine failure | 0/1 | 339 (3.39%) | Target |
| TWF / HDF / PWF / OSF / RNF | 0/1 | 46 / 115 / 95 / 98 / 19 | Failure-mode flags. **Post-event, so they must not be used as predictors** |

**Not present in the data:** timestamps, machine IDs, maintenance or work-order records, repair actions and their outcomes, costs, RUL labels, vibration/acoustic/current/oil signals, operator notes.

### C.2 Target and failure modes [Data]
- Failures by Type: L 3.92%, M 2.77%, H 2.09%. This matches the paper (p.75).
- Number of modes per failed row: 306 have one, **23 have two, 1 has three**, and **9 have none**. Mechanism labels are therefore **multi-label**, not multi-class. Combinations: PWF+OSF 11, HDF+OSF 6, HDF+PWF 3, TWF+OSF 2, TWF+RNF 1, TWF+PWF+OSF 1.
- **RNF is effectively unusable as a label:** 19 flags, but **18 of them have `Machine failure` = 0**.
- **27 inconsistent rows** = 9 failures with no mode + 18 RNF flags on non-failures. This matches the paper's count.

### C.3 The labels follow deterministic, documented rules [Data, UCI]
We re-derived each mode from the UCI generating rules and compared the result with the flags:

| Mode | Documented rule [UCI] | Agreement with flags [Data] |
|---|---|---|
| HDF | (T_proc − T_air) < 8.6 K **and** speed < 1,380 rpm | **115/115, zero mismatches** |
| PWF | Power < 3,500 W **or** > 9,000 W | **95/95, zero mismatches** |
| OSF | wear × torque > 11,000 (L) / 12,000 (M) / 13,000 (H) min·Nm | **98/98, zero mismatches** |
| TWF | Tool replaced or fails at a random wear between 200–240 min | Stochastic; observed wear at TWF is 198–253; every TWF is the last row of its tool cycle (46/46) |
| RNF | 0.1% random chance | Noise; not learnable |

So **287 of 339 failures (84.7%) are exact functions of the same-row process variables**. The remaining 52 are TWF-only (43, stochastic within a wear window) or have no mode flag (9).

**Documentation vs. file discrepancies:** UCI states 51 tool failures and 69 replacements, but the file has 46 TWF and 74 replacements (the total of 120 cycles matches). UCI says RNF occurs 5 times, but the file has 19 flags. We will **trust the file and report these discrepancies**.

**Why this matters (key insight) [Inference]:**
1. **Ground truth for "why" exists for every rule-based failure.** That is rare in PdM, and it allows *automatic, quantitative* evaluation of whether an explanation (SHAP or LLM text) names the correct mechanism. Real-plant data would need expert labeling for this.
2. **A caution:** because the generator is known, anyone who hard-codes the thresholds can "predict" HDF/PWF/OSF perfectly. Our design must keep those thresholds **out of the model features and out of the LLM prompt**, or the evaluation becomes circular (§F.5).

### C.4 The dataset is time-ordered [Data]
- Air and process temperature are random walks along UDI (lag-1 autocorrelation 0.999), consistent with UCI's description.
- Tool wear increases monotonically within a tool life and resets 119 times, giving 120 cycles.
- **Consequences:**
  - A random stratified split puts temporally adjacent, nearly identical thermal states into both train and test. This is mild leakage-like optimism for temperature-driven mechanisms (HDF) and needs testing.
  - A **blocked split by UDI or by tool cycle** is possible and more realistic. This is exactly the author's stated future work.

### C.5 Prediction *before* failure: what the data does and does not support [Data + Inference]
- Every failure label is a function of the **same row's** process variables. The native task is therefore **per-process risk detection**: given this process's conditions, will it fail? If rotational speed, torque targets and tool state are known at process start, this works as a **pre-process risk check**. If torque is only measured during cutting, it is **concurrent detection**. We must state this framing explicitly and not call it "forecasting".
- **Genuine look-ahead is possible only for slowly varying states:**
  - **TWF and OSF:** driven by tool wear, which accumulates predictably within a cycle. OSF occurs only at wear 172–253 with torque 46–75 Nm.
  - **HDF:** the low-ΔT regime persists. 720 rows with ΔT < 8.6 K form 38 contiguous episodes, and all 115 HDF events fall inside them.
  - **PWF and RNF:** depend on per-row independent speed/torque or pure chance, so they are **not forecastable**.
- Naive horizon labels ("any failure in the next k processes") are dense (24.7% positive at k = 10) and dominated by unforecastable events. A horizon formulation would need to be **mechanism-specific** to be meaningful.

### C.6 Data quality, outliers, leakage, imbalance [Data]
- **Outliers (IQR rule):** torque has 69 outliers with a **failure rate of 0.899**, and speed has 418 with a rate of 0.084. These are signal (PWF), **not noise**, and must not be removed.
- **Leakage:** the mode flags (post-event) must be excluded from predictors. UDI and Product ID must also be excluded, since UDI encodes time and tool cycle.
- **Imbalance:** 3.39% overall. Per mechanism in a 20% test split, expect only about **HDF 23, OSF 20, PWF 19, TWF 9** positives, so per-mechanism metrics will have wide CIs. Use repeated CV or bootstrapping.
- **Near-miss non-failures** (useful for testing explanations and false alarms): 340 rows near the HDF boundary, 227 near PWF and 128 near OSF (heuristic margins).

### C.7 Suitability for our four questions
| Question | Supported? | Notes |
|---|---|---|
| **Will it fail?** | ✅ Per-process risk; ⚠️ look-ahead only for TWF/OSF/HDF | No timestamps or RUL label; look-ahead must be mechanism-specific |
| **Why?** | ✅ **Strong**: mechanism ground truth for 287 rule-based failures + 46 TWF | Attribution ≠ causation in general; here it can be *checked* against the generator, but only on synthetic data |
| **What to do?** | ⚠️ Partially | There are **no maintenance actions or outcomes** in the data. A mechanism → action mapping needs external, cited engineering knowledge. Real effectiveness cannot be measured, only appropriateness |
| **How reliable is the explanation?** | ✅ | Faithfulness to supplied evidence and correctness against ground truth can both be computed automatically |

---

## D. Research-gap analysis

### D.1 Verdict on the initial hypothesis
> *"The existing research focuses on predicting failures without explaining why."*

**Not supported for this paper.** It already provides global and local SHAP explanations and checks them against failure physics (§B.8). A reviewer who knows this paper, or Matzka (2020), would reject "adding SHAP" as a contribution.

**What *is* supported** is a narrower and more defensible gap: the paper explains **which features** drive a **binary** alarm, but it does not (i) identify the **mechanism** per alarm, (ii) turn the explanation into **specific, communicable maintenance actions**, or (iii) **measure** whether the explanations are correct and faithful at instance level. All three are explicitly or implicitly left open by the author (§B.10–B.11).

### D.2 Evidence-based gap table

Rows are ordered by strength. "Retained" means the gap is supported by the paper, the data and the literature.

| # | Gap | Evidence from the paper | Related / competing work | Why it matters in industrial PdM | How we address it | Experiments needed | Remaining limitations |
|---|---|---|---|---|---|---|---|
| **G1** ★ | **No quantitative evaluation of whether natural-language explanations or recommendations are faithful to model evidence and correct about the failure mechanism** | No LLM or NL output; correctness of explanations asserted from global plots + one case (pp.82–85) | Lukens & Ali 2023 (rubric); Deng et al. 2024 (qualitative); Ichmoukhamedov et al. 2024 (generic SHAP faithfulness; LLMs override flipped signs); Hosseini et al. 2026 (AI4I + LLM, evaluation unknown) | A fluent but wrong cause sends technicians to the wrong subsystem; unverified LLM advice is a safety and trust risk | Dual-reference scoring: faithfulness vs evidence packet, correctness vs generator mechanism; hallucination, consistency, verifier | E0–E5 conditions, A1, R1 perturbation, S1; automatic metrics (§H) | Synthetic ground truth; no human evaluation, so no usefulness claims |
| **G2** | **Binary output → undifferentiated "inspect" action** | Author's own future work (pp.85–86); Table 11 policies are inspect/not | Presciuttini et al. 2024 (explanation → decision flowchart, no LLM); Hosseini et al. 2026 (LLM mitigation actions) | HDF needs cooling, OSF load/tool action, PWF parameter review; one action for all wastes effort | Multi-label mechanism heads + cited mechanism cards inside the cost-sensitive layer | Per-mechanism PR-AUC/MCC/Brier with CIs; action appropriateness | No real action outcomes; TWF has few positives and is stochastic |
| **G3** | **Instance-level explanation validity not measured** although ground truth exists | Mode flags kept "for interpretation" (p.71) but no agreement rate reported | Matzka 2020; Torcianti & Matzka 2021 (XAI on AI4I, no instance-level ground-truth rate found) | Plausible-looking SHAP can still point to the wrong mechanism in individual cases | Validity (top-k SHAP vs governing variables, vs chance) and discriminability (SHAP-only mechanism recovery vs mechanism heads) | H2a hit@1/hit@2 with permutation test; H2b recovery accuracy vs heads (§H.2) | Shows agreement with the generator, not real-world causation |
| **G4** | **Correlated-feature attribution instability** | SHAP, permutation and gain disagree (p.82; ρ(Power, Torque) = 0.98) | General SHAP-under-correlation literature (to be cited in Stage 3) | Narratives built on unstable rankings will contradict each other | Mechanism-grouped SHAP (additive) as the evidence fed to the LLM | A1 ablation; rank stability | Grouping is a design choice; must be justified physically |
| **G5** | **Validation ignores the dataset's time order** | Random stratified split (p.72); snapshot limitation acknowledged (p.85) | Not systematically searched yet | Random splits can overstate performance on autocorrelated process data | Report random (comparability) **and** blocked/tool-cycle splits | Metric deltas with CIs | Single synthetic sequence; one machine |
| G6 | Single split, no CIs, small reporting inconsistencies, no code | Table 9; L8–L9 (§B.11) | — | Reproducibility | Replication with repeated seeds/bootstrap; release code | P0 replication | A rigor point, not a contribution |
| G7 | Cost model omits TP and mechanism-specific costs | Eq. 7 (p.74) | Efat et al. 2026 (cost/NPV framing) | Real decisions depend on action cost | Optional sensitivity analysis only | — | No real cost data; **not recommended as a core claim** |

**Rejected candidate gaps** (from the brief, not supported):
- *"Prediction without interpretable explanations."* Rejected: the paper uses SHAP (§B.8).
- *"Evaluating whether early intervention reduces downtime/cost."* Not testable: the data contains no interventions or outcomes. At most a simulated expected cost.

**Strongest candidate: G1, enabled by G2 + G3.** G1 is where the literature is thinnest and where this dataset gives us something most PdM data cannot: an independent ground-truth mechanism for 287 of 339 failures, so correctness can be scored automatically. G2 is required because a report cannot name a mechanism-specific action from a binary model. G3 is required because faithful narration of a *wrong* attribution would still be wrong. Together they turn "we added an LLM" into a measurable scientific question.

### D.3 Literature evidence (2022–2026)

Search was done in October 2026 with web search, without Scopus or Google Scholar access. IEEE Xplore, ScienceDirect and MDPI blocked automated fetching, so some details rest on index records.

**Verification status:**
- ✔ = we opened the source page ourselves.
- ◐ = confirmed only via index or search snippets; check before citing.
- **[PR]** = peer-reviewed; **[PP]** = preprint.

**(1) LLM + XAI for PdM on AI4I 2020: the closest competitor**
- ◐ **Hosseini, S. I., Rožanec, J. M., & Mladenić, D. (2026).** *A Causality-Enhanced Explainable Artificial Intelligence Framework for Predictive Maintenance: Taxonomies and Large Language Model-Powered Explanations and Recommendations.* Indexed as "posted content", publisher Elsevier (likely SSRN) **[PP]**. Index: https://ouci.dntb.gov.ua/en/works/4EGaXkJq/
  - Combines SHAP, temporal causal discovery (VARLiNGAM) and counterfactuals. An LLM builds signal taxonomies and writes persona-specific briefs, checklists and mitigation actions.
  - Evaluated on **AI4I 2020** and Azure-PM. Its abstract calls both "real-world", but both are synthetic.
  - **We could not access the full text**, so we don't know whether it measures faithfulness or hallucination.
  - **Consequence:** "an LLM + SHAP pipeline on AI4I" is **not novel** and must not be claimed as such.
- ◐ Patel & Adisha (2026), *XAgentMaint*, ASI Conference proceedings (Kennesaw State): XGBoost + RAG + ReAct agent on NASA C-MAPSS, with expert-rated "explanation fidelity" and a user study. Not AI4I, and no hallucination metric.

**(2) LLMs / RAG for maintenance recommendations and PHM**
- ✔ **Lukens, S., & Ali, A. (2023).** Evaluating the Performance of ChatGPT in the Automation of Maintenance Recommendations for PHM. *Annual Conf. PHM Society* 15(1). doi:10.36001/phmconf.2023.v15i1.3487 **[PR]**. Rubric-based evaluation of LLM recommendations from PHM alerts. Closest precedent for *evaluating* LLM maintenance advice; not grounded in feature attributions.
- ◐ Lukens, McCabe, Gen & Ali (2024). LLM Agents as PHM Copilots. *PHM Society* 16(1). doi:10.36001/phmconf.2024.v16i1.3906 **[PR]**. Recommender and evaluator agents; self-evaluation only.
- ◐ Deng, Namoano, Zheng, Khan & Erkoyuncu (2024). From Prediction to Prescription: LLM Agent for Context-Aware Maintenance Decision Support. *PHME 2024*, pp. 478–487 **[PR]**. GPT-4 agent with retrieval; recommendations assessed qualitatively.
- ◐ Kirubanandan (2025). Causal-Aware LLM Agents for PHM Co-pilots. *PHM Society* 17(1), poster. doi:10.36001/phmconf.2025.v17i1.4321 **[PR]**
- ◐ Harbola & Purwar (2025). PARAM: Prescriptive Agents based on RAG for Automated Maintenance. arXiv:2508.04714 **[PP]**
- ◐ Surveys: Li, Wang & Sun, *ChatGPT-like foundation models for PHM* (arXiv:2305.06472) **[PP]**; Tao et al., *An Outline of PHM Large Model* (arXiv:2407.03374; journal version reported in MSSP 2025) **[PP/◐]**

**(3) Turning SHAP into narratives with LLMs, and measuring faithfulness**
- ✔ **Ichmoukhamedov, T., Hinns, J., & Martens, D. (2024).** How good is my story? Towards quantitative metrics for evaluating LLM-generated XAI narratives. arXiv:2412.10220 **[PP]**
  - Measures rank, sign and value agreement between the narrative and the SHAP table.
  - When SHAP signs were deliberately flipped, the manipulated signs "appear to get corrected a surprisingly large number of times": the LLM followed its prior knowledge instead of the evidence. **This directly motivates our faithfulness-vs-correctness separation and our evidence-perturbation test (R1).** Generic tabular data, not PdM.
- ✔ / ◐ Martens, Hinns, Dams, Vergouwen & Evgeniou. *Tell Me a Story! Narrative-Driven XAI with LLMs* (arXiv:2309.17057; journal version reported as *Decision Support Systems* 191, 2025, ◐). SHAPstories are evaluated by a user study (convincingness, comprehension); faithfulness is not measured quantitatively.
- ◐ Zytek et al. (2024). *Explingo* (arXiv:2412.05145; IEEE BigData 2024). Narrator + LLM grader for accuracy, completeness and fluency.
- ◐ Slack et al. *TalkToModel* (arXiv:2207.04154; Nature Machine Intelligence 2023). Conversational explanations of tabular models.

**(4) Grounding and hallucination evaluation methods to borrow**
- ◐ FActScore (Min et al., EMNLP 2023): atomic-claim verification.
- ◐ SelfCheckGPT (Manakul et al., EMNLP 2023): consistency across samples.
- ◐ RAGAs (Es et al., EACL 2024 demos): faithfulness to the supplied context.
- ◐ MiniCheck (Tang et al., EMNLP 2024): checking claims against a grounding document.
- ◐ Zheng et al. (NeurIPS 2023 D&B): LLM-as-judge agreement and its biases.

**(5) XAI-for-PdM surveys**
- ◐ Cummins et al. (2024). Explainable Predictive Maintenance: A Survey… *IEEE Access* 12 (arXiv:2401.07871) **[PR]**
- ◐ Amaliah, Tjahjono & Palade (2025). Human-in-the-Loop XAI for PdM: a systematic review. *Electronics* 14(17), 3384 **[PR]**. Reportedly flags limited empirical exploration of generative AI; **confirm the wording before quoting**.

**(6) AI4I 2020 work that already does XAI or calibration (why "adding SHAP" is not new)**
- ✔ Matzka, S. (2020). Explainable Artificial Intelligence for Predictive Maintenance Applications. *2020 3rd Int. Conf. on AI for Industries (AI4I)*, IEEE, pp. 69–74. doi:10.1109/AI4I49448.2020.00023 (from the paper's ref. [4]; venue confirmed) **[PR]**. Dataset: UCI doi:10.24432/C5HS5C ✔.
- ◐ Torcianti & Matzka (2021). XAI for PdM using a local surrogate model. AI4I 2021. doi:10.1109/AI4I51902.2021.00029 **[PR]**
- ◐ Presciuttini, Cantini & Portioli-Staudacher (2024). From Explanations to Actions: SHAP, LIME and Counterfactual Analysis for Maintenance Decisions. ICECCME 2024 (IEEE) **[PR]**. AI4I, explanation → decision flowchart, no LLM.
- ◐ Efat, Rabbi & Islam (2026). A Calibrated ML Framework for PdM in Industry 4.0. IEOM Asia Pacific 2026. doi:10.46254/AP07.20260391 **[PR]**. AI4I with calibration, cost thresholds and conformal prediction; overlaps the Balcioglu baseline.

**What the literature implies [Inference]**
1. A **pipeline** of ML → SHAP → LLM recommendations on AI4I already exists (Hosseini et al., preprint; plus public hobby repositories). It cannot be our contribution.
2. LLM-for-maintenance papers evaluate advice with **rubrics, experts or qualitative examples** (Lukens & Ali 2023; Deng et al. 2024). The quantitative faithfulness work (Ichmoukhamedov et al.) is **generic and has no physical ground truth**.
3. We found **no study that scores LLM maintenance explanations against both (a) the model's own evidence and (b) an independent ground-truth failure mechanism**. Nor did we find one that pairs this with grounding ablations, a template baseline, evidence-perturbation robustness and run-to-run consistency. That is the most defensible space. This is "not found in our search", **not** "does not exist".

---

## E. Proposed research direction

### E.1 Primary (recommended): verifiable, mechanism-aware LLM maintenance reports
Extend the paper's cost-sensitive pipeline with multi-label mechanism heads and grouped SHAP. Feed a structured evidence packet to a schema-constrained LLM, add a code-based verifier, and **evaluate the reports against two references**:
- the model's own evidence (faithfulness);
- the benchmark's documented failure mechanism (correctness).

Baselines are a deterministic template and an LLM-only condition, followed by grounding ablations and an evidence-perturbation robustness test. This addresses G1 + G2 + G3 (+ G4, G5 as secondary results). Full design is in §F–§H.

### E.2 Alternative A: mechanism-specific early warning from the dataset's hidden time order
Use the UDI ordering (§C.4–C.5) to predict **TWF/OSF risk within the next N processes** from the tool-wear trajectory, and **HDF risk** from thermal-regime episodes. The LLM explains the trend ("risk rising because tool wear is approaching…"). This addresses the author's temporal future work.

### E.3 Alternative B: interactive "what-if" decision support
An LLM with tool calling queries the model, SHAP and counterfactuals (e.g., DiCE) to answer engineer questions ("what speed would bring risk below the threshold?"). Counterfactual recommendations are verified by re-scoring them with the model.

### E.4 Comparison
| Criterion | **Primary** | Alternative A | Alternative B |
|---|---|---|---|
| Novelty | **Moderate–good**. Pipeline not new (Hosseini et al.), but the dual-reference, ablated evaluation was not found in our search | Moderate; horizon reformulation of AI4I not yet searched in the literature | Low–moderate (TalkToModel, Hosseini counterfactuals, agentic PdM papers) |
| Feasibility for a course team | **High**: 10k rows, CPU-only ML, ~10k short LLM calls | Medium: label design is subtle; PWF/RNF not forecastable | Medium–low: agent engineering, harder to make reproducible |
| Technical complexity | Medium | Medium | High |
| Evaluation requirements | **Fully automatic** (ground truth exists) | Automatic (lead time, horizon PR-AUC) | Needs a **user study** to be convincing |
| Risk of "it just exploits the synthetic generator" | Medium (mitigated by §F.5 rules) | **High**: look-ahead is a direct artifact of the generator's random walk and wear increments | Medium |
| Expected contribution | Evidence on *when* LLM explanations can be trusted in PdM, plus a reusable protocol | Shows that per-process AI4I results ≠ early warning | A demo system; weaker scientific claim |
| Fit with the four questions (fail / why / what / reliable) | ✅ / ✅ / ✅ (appropriateness) / ✅ | ✅ (look-ahead) / ✅ / ⚠️ / ⚠️ | ⚠️ / ✅ / ✅ / ⚠️ |

**Recommendation: Primary.** Alternative A's *blocked-validation* component is already folded into the primary design as a secondary result. A full look-ahead study is a natural follow-up paper.

---

## F. Proposed methodology (primary direction)

### F.1 Design principle [Recommendation]
**Deterministic components decide; the LLM explains and communicates.** The ML model produces risk and mechanism probabilities. Deterministic code applies the cost threshold and urgency rules. XAI produces the evidence. The LLM's only job is to turn a *structured evidence packet* into a clear, constrained report, and an automatic verifier checks that report. This keeps the LLM out of the prediction path (so it cannot affect accuracy), and it makes every claim checkable.

### F.2 Architecture and data flow
```
ai4i2020.csv
  │  Stage 1: Data preparation
  │   - drop UDI/Product ID from X (keep UDI for splitting); mode flags → auxiliary labels only
  │   - 4 physics-derived features (as in paper, for comparability); NO generator thresholds
  │   - splits: (a) stratified random 80/20 [comparability]  (b) temporally blocked by UDI / tool cycle
  ▼
  Stage 2: Prediction
  │   2a Binary failure model (GB / RF / LightGBM; LR baseline) → calibrated p(fail)
  │   2b Mechanism heads, one-vs-rest: HDF, PWF, OSF, TWF (RNF excluded) → calibrated p(mode)
  │   2c Cost-sensitive decision layer (paper's t* = C_FP/(C_FP+C_FN)) → alarm yes/no
  ▼
  Stage 3: Explanation
  │   TreeSHAP for the binary model and each mechanism head
  │   Mechanism-grouped SHAP (sum of SHAP within physical groups; valid by additivity):
  │     thermal {T_air, T_proc, TempDiff} · mechanical {speed, torque, Power}
  │     wear-load {tool wear, Strain, WearSpeed} · product {Type}
  ▼
  Stage 4: Evidence packet (JSON, per case)
  │   readings · percentile of each reading vs training data · p(fail) · threshold · alarm
  │   p(mode) for each mechanism · top grouped and feature SHAP with sign · known data limitations
  │   + mechanism knowledge cards (qualitative description, candidate actions, checks; cited)
  ▼
  Stage 5: LLM report generation (grounded prompting, schema-constrained JSON output)
  │   fields: risk_level · suspected_mechanisms[] (with evidence refs) · explanation
  │           recommended_actions[] (chosen ONLY from card action list) · urgency (copied from rule)
  │           uncertainty_and_caveats · additional_diagnostics_needed
  ▼
  Stage 5b Automatic verifier (pure code)
  │   numbers match packet · cited features ∈ packet · mechanism consistent with heads
  │   actions ∈ allowed list · no unsupported sensors/entities · schema valid
  │   → pass / flag / regenerate (ablation: with vs without)
  ▼
  Stage 6: Evaluation, fully automatic (predictive · explanation validity · report faithfulness/correctness · hallucination · consistency · latency)
```

### F.3 Why each choice (with alternatives considered)
| Decision | Recommended | Alternatives considered and why not (yet) |
|---|---|---|
| ML model | Tree ensembles (GB/RF/LightGBM); the paper shows they are statistically tied | Deep nets: no benefit on 10k tabular rows, harder to explain |
| Mechanism prediction | **Multi-label one-vs-rest** heads | Multi-class: 24 failures have 2–3 simultaneous modes, so multi-class would discard information |
| Imbalance | Class weights + cost threshold; **no resampling** | The paper shows resampling hurts PR-AUC and calibration (Table 7) |
| XAI | TreeSHAP + **mechanism-grouped** SHAP | Raw per-feature SHAP is unstable under correlation (paper p.82). LIME is slower and less stable. Counterfactuals (DiCE) belong to Alternative B |
| LLM grounding | **Grounded prompting with an in-prompt knowledge base** | **RAG is not justified here.** The knowledge base is about 5 short mechanism cards, which fit in the prompt, and retrieval would only add a failure point. RAG becomes appropriate only if real manuals or work orders are obtained. Fine-tuning: there is no labelled explanation corpus |
| Output | Schema-constrained JSON + closed action vocabulary | Free text is hard to verify automatically and invites hallucinated actions |
| Decision authority | Deterministic code (alarm, urgency) | Letting the LLM decide urgency mixes generation with decision and is untestable |
| LLM model | **Decided (D2): one open-weight, instruction-tuned model from Hugging Face, run on a Colab GPU.**<br>Selection criteria: (1) ungated, permissive licence (e.g., Apache-2.0) so anyone can reproduce; (2) fits a 16 GB Colab GPU in 4-bit; (3) reliable at JSON output.<br>Example candidates: Qwen2.5-7B-Instruct, Mistral-7B-Instruct-v0.3, or a newer equivalent available at run time.<br>**Freeze the repo id + commit revision before the test run.** Optional: a second, smaller open-weight model for a model-sensitivity check | Hosted API: not available to the team. Gated models (e.g., Llama): licence gating hinders reproducibility. Models > 8B: will not fit a free Colab GPU comfortably |

### F.4 Maintenance knowledge cards [Recommendation]
For each mechanism (HDF, PWF, OSF, TWF) the card holds a qualitative description, the governing variables, 2–4 candidate inspection or maintenance actions, and the checks needed to confirm. Each card is **cited** to engineering sources (for example the Matzka/UCI mechanism descriptions and machining-maintenance references).
**Per D3 there is no human reviewer**, so the following rules apply:
- **Every action must carry a citation.**
- Actions stay generic and conservative: inspect, verify, check. Examples: check the cooling or ventilation path; review spindle-speed and torque set-points; inspect or replace the tool.
- The validity of the mechanism → action mapping is reported as a **limitation**, not a result.

**As built in P3 (21 Oct 2026):**
- **Sources:** 4 cards, 6 actions and 4 checks, each cited to one of:
  - UCI AI4I mechanism documentation;
  - Balcioglu (2026, p.84), the HDF → cooling/ventilation action;
  - ISO 17359:2018, generic verification and monitoring;
  - ISO 8688-2:1989, direct tool-wear measurement.
- **Scope of the standards:** they are cited only for their published scope; their full texts were not read.
- **Files:** `artifacts/p3_frozen/knowledge_cards.json`.
**Cards must not contain the generator's numeric thresholds** (8.6 K, 1,380 rpm, 3,500/9,000 W, 11,000–13,000 min·Nm). The thresholds are used *only* to produce the evaluation ground truth.

### F.5 Guarding against circular evaluation
- The LLM never sees mode flags, rule outputs or thresholds.
- Mechanism "ground truth" comes from flags and rules and is used only by the evaluation code.
- We run a **sensitivity condition** where the thresholds *are* given to the LLM, to show how much a reviewer's "it just applied the rules" concern would change the results. It is reported separately and not as our method.

---

## G. Research questions, hypotheses, objectives, contributions

### G.1 Working title (draft)
*"From Alarm to Action: Mechanism-Aware, Evidence-Grounded LLM Maintenance Reports with Ground-Truth Faithfulness Evaluation on a Known-Physics Benchmark"*

### G.2 Problem statement
Cost-sensitive, explainable PdM classifiers such as Balcioglu (2026) tell engineers *that* a process is at risk and *which features* drive the score. They do not identify the failure mechanism per alarm, so the recommended action is an undifferentiated inspection. They also deliver explanations as SHAP plots whose instance-level correctness is not measured. LLMs could translate model evidence into actionable reports, but without grounding and verification they may state unsupported causes, values or actions. It is unknown whether, and under which grounding conditions, LLM-generated maintenance reports are **faithful to model evidence and correct about the failure mechanism**, and how close they come to the reliability of a deterministic template.

### G.3 Research questions
- **RQ1 (prediction):** How accurately can mechanism-specific failure risk (HDF, PWF, OSF, TWF) be predicted from per-process conditions, and how do binary and mechanism-level performance change under temporally blocked versus random validation?
- **RQ2 (explanation validity):** For correctly flagged failures, (a) how often do the top instance-level SHAP attributions fall within the governing variables of the ground-truth mechanism, relative to a chance baseline? (b) Can the mechanism be recovered from the attributions alone as accurately as from dedicated mechanism heads? *(Reframed 21 Oct 2026, D6.)*
- **RQ3 (grounding):** Does providing an LLM with structured model evidence (probabilities, grouped attributions, mechanism knowledge cards) improve the mechanism correctness, faithfulness and action appropriateness of maintenance reports compared with an LLM given raw readings only? How large is the remaining gap to a deterministic template, which is faithful by construction?
- **RQ4 (reliability):** How often do grounded LLM reports hallucinate or contradict their evidence, including when the evidence is deliberately perturbed? How consistent are they across repeated generations, and how much does an automatic verifier reduce these errors, at what latency and compute cost?

### G.4 Hypotheses (to be tested, not assumed)
- **H1:** Evidence-grounded reports (E4/E5) achieve higher mechanism correctness and lower hallucination rates than LLM-only reports (E1).
- **H2a (validity):** The top-1 and top-2 SHAP features of true-positive alarms fall within the true mechanism's governing variables more often than under a random feature ranking.
- **H2b (discriminability):** Mechanism recovery from SHAP alone is *less* accurate than the mechanism heads, because mechanisms share governing variables (speed: HDF/PWF; torque: PWF/OSF; tool wear: OSF/TWF). This justifies passing head probabilities, not only attributions, to the LLM.
- *Grouped vs raw SHAP* is no longer an RQ2 hypothesis. Physical groups cannot separate OSF from TWF, and their coarser categories would inflate any agreement score. It is tested as **LLM input in ablation A1 (RQ3)**, two-sided (exploratory).
- **H3:** With full grounding and verification (E5), LLM reports come within a pre-specified margin of the template baseline (E0) on numeric fidelity, evidence faithfulness and mechanism correctness; LLM-only reports (E1) do not. *(The margin is fixed before the test run. If H3 fails, the template is the safer choice. That is a valid result.)*
- *Out of scope (D3):* whether LLM reports are clearer, more useful or more trusted than templates. That needs a human study and is stated as future work.
- The LLM does **not** change predictive accuracy by design; it is evaluated separately.

### G.5 Objectives
1. Replicate the paper's cost-sensitive binary pipeline and extend it with calibrated, multi-label mechanism-risk heads, evaluated under random and temporally blocked validation.
2. Quantify instance-level explanation validity (vs chance) and mechanism discriminability (vs mechanism heads) of SHAP attributions against the benchmark's documented failure mechanisms.
3. Design an evidence packet, cited mechanism knowledge cards, a schema-constrained LLM report generator, and an automatic verifier.
4. Evaluate report quality automatically (faithfulness, correctness, hallucination, consistency, uncertainty communication, latency) against template and LLM-only baselines, with ablations and an evidence-perturbation test.

### G.6 Defensible contributions (worded to avoid unverified "first" claims)
*Positioning:* an ML → SHAP → LLM pipeline on AI4I already exists (Hosseini et al., 2026 preprint). Our claims therefore rest on **evaluation and verification design**, not on the pipeline itself. The final wording must be checked against that paper's full text.
1. **A mechanism-aware extension of a cost-sensitive PdM decision layer** that moves from "inspect" to mechanism-specific recommendations. This directly addresses the future work stated by Balcioglu (2026, pp.85–86).
2. **An instance-level explanation-validity audit** using AI4I 2020's deterministic generating rules as ground truth. It measures whether attributions point to the right physical variables (vs chance) and whether they can distinguish mechanisms that share variables (vs dedicated mechanism heads).
3. **A grounding-and-verification design for LLM maintenance reports**: structured evidence packet, closed action vocabulary, deterministic decision authority, and a code-based verifier.
4. **A reproducible evaluation protocol for LLM-generated maintenance explanations** that separates faithfulness (to evidence) from correctness (to ground truth), with template and LLM-only baselines and ablations. All code, prompts and outputs will be released.
5. *(Secondary)* Evidence on how random vs temporally blocked validation affects reported performance on AI4I 2020.

### G.7 Significance
- **Scientific:** a measurable answer to whether LLM explanations in PdM are faithful and correct. Usually this can only be judged by experts; here a known-physics benchmark makes it automatic.
- **Practical:** a pattern (deterministic decisions, LLM communication, code verification) that plants could reuse with their own manuals.

### G.8 Boundaries of the study
- Synthetic, single-machine, process-level data. No real maintenance outcomes, so **no claims of reduced downtime, cost or improved safety**; expected cost is simulated only.
- Recommendations are **decision support requiring engineering validation**, not autonomous diagnosis.
- Feature attribution shows model associations; agreement with the generator is not proof of physical causation in real plants.
- **No human or expert evaluation (D3).** The study makes no claims about clarity, usefulness or trust of the reports, and the mechanism → action mapping is validated only by its citations.
- No RAG over real manuals, no look-ahead early-warning analysis, and no field deployment (all future work).

---

## H. Experimental protocol

### H.1 Predictive performance (Stage 2)
- **Metrics:** PR-AUC (primary), ROC-AUC, precision, recall, F1, MCC, FNR/FPR, confusion matrix, Brier score with reliability diagram, and expected cost at the paper's cost ratio plus a sensitivity analysis. Reported **per mechanism** as well as for the binary model. Accuracy is never used as the sole metric.
- **Validation:**
  - (a) Stratified random 80/20 with the **same protocol as the paper**, to show we reproduce it.
  - (b) **Temporally blocked** (train on early UDI, test on later UDI; or GroupKFold by tool cycle), which tests generalization under the time-ordering found in §C.4.
  - Repeated seeds (e.g., 5) and/or bootstrap 95% CIs on test metrics.
- **Baselines:** majority/no-alarm; logistic regression; the paper's GB configuration (replication); our ensemble.
- **Lead time:** not claimed. The task is per-process risk detection. Look-ahead analysis (TWF/OSF from the tool-wear trajectory, HDF from thermal episodes) is **out of scope per D4** and stated as future work.

### H.2 Explanation validity (Stage 3)
*(Reframed 21 Oct 2026, D6.)* TreeSHAP of the binary base model (tuned GB, log-odds), on two case sets:
- **Primary:** true-positive alarms on the random-split test set with ≥ 1 known mode.
- **Secondary:** all failures with a known mode, using cross-fitted (10-fold, out-of-fold) SHAP for statistical power.

**Governing-variable sets** are fixed before analysis from the UCI generating rules. Each derived feature maps to the mechanism it was designed for (paper Table 2). Each raw variable maps to every rule that uses it.

| Mechanism | Governing variables G(m) |
|---|---|
| HDF | TempDiff, AirTemp, ProcTemp, RotSpeed |
| PWF | Power, Torque, RotSpeed |
| OSF | Strain, ToolWear, Torque, TypeOrd |
| TWF | ToolWear, WearSpeed |

For multi-mode failures, the union of the governing sets (H2a) or any true mode (H2b) counts.

- **H2a, validity:** hit@1 and hit@2 measure whether the top-1 feature, or at least one of the top 2, by positive SHAP lies in G(true mode). They are compared with the **chance rate** under a uniform random ranking of the 10 features: |G|/10 for hit@1, and 1 − C(10−|G|, 2)/C(10, 2) for hit@2. Significance comes from a permutation test (random rankings). Results are reported per mechanism with bootstrap CIs.
- **H2b, discriminability:** the mechanism is recovered from SHAP alone with two rules fixed in advance:
  - **(i) Top-feature rule:** the mechanism(s) whose G contains the top-1 feature. Ties get expected credit |candidates ∩ true| / |candidates|.
  - **(ii) Signature-mass rule:** argmax of the mean positive SHAP over G(m).

  Both are compared with the mechanism heads' top-1 accuracy on the same cases (paired bootstrap of the difference) and with a uniform 4-way guess.
- **Attribution stability (descriptive):** agreement of the top-1 feature across bootstrap refits of the base model.
- **Grouped vs raw SHAP:** tested only as LLM input (A1, §H.3).
- **Caveat stated in the paper:** agreement shows the model learned the generator's associations. It is not proof of physical causation in real plants.

### H.3 Report generation conditions (same test cases for all)
| ID | Condition | Purpose |
|---|---|---|
| E0 | **Template NLG** (no LLM): fills fixed sentences from packet + card | **Faithfulness reference**: faithful by construction, cheap. Measures how much reliability an LLM gives up |
| E1 | **LLM-only**: raw readings + generic instruction (no model, SHAP or cards) | Does ML/XAI evidence matter? |
| E2 | LLM + model probabilities (binary + mechanism) | Effect of predictions alone |
| E3 | E2 + grouped SHAP | Effect of attribution evidence |
| E4 | E3 + knowledge cards (**full method**) | Effect of domain grounding |
| E5 | E4 + automatic verifier/regeneration | Effect of verification |
| A1 | E4 with raw (not grouped) SHAP | Grouped vs raw attributions as LLM input: does grouping correlated features (G4) change mechanism correctness, faithfulness and sign contradictions? Two-sided, exploratory (D6) |
| S1 | E4 + generator thresholds in prompt | Circularity sensitivity only (§F.5) |
| R1 | E4 with **perturbed evidence** (e.g., grouped attributions swapped between mechanisms in a subset of packets) | Does the LLM report the *supplied* evidence or revert to its priors? Motivated by Ichmoukhamedov et al. (2024), whose LLMs "corrected" flipped SHAP signs. Separates faithfulness from correctness |

**Case set (from the random-split test set; see the Stage 2 findings in §K.0):** all test alarms (TP + FP at the cost-optimal threshold), all false negatives, and a stratified sample of true negatives including near-misses. This comes to roughly 200–300 cases, to be fixed once Stage 2 results are known.

**Run plan (sized for Colab):**
- All conditions run once with greedy decoding.
- Consistency repeats (*r* = 5, sampled) only for **E1 and E5**.
- R1 and S1 run on a fixed random subset of about 100 cases.
- A **pilot of about 20 cases** measures throughput before the full run, and repeats are adjusted to fit the GPU budget.

### H.4 Report metrics
| Metric | Definition | Automatic? |
|---|---|---|
| Schema validity | % outputs that parse and validate | ✅ |
| **Numeric fidelity** | % of quoted numbers that exactly match the packet | ✅ |
| **Evidence faithfulness** | Precision/recall of cited drivers vs top-k packet attributions; sign contradictions | ✅ |
| **Mechanism correctness** | Stated mechanism(s) vs ground-truth flags (accuracy, macro-F1; multi-label aware) | ✅ |
| Head consistency | Stated mechanism agrees with the model's mechanism head | ✅ |
| **Hallucination rate** | Unsupported sensors (vibration, oil…), invented values or mechanisms (lexicon + packet check) | ✅ |
| **Action appropriateness** | Recommended action ∈ card actions for the true mechanism | ✅ (the mapping itself is validated only by citations, D3) |
| Multi-mechanism coverage | In cases with ≥ 2 true modes (24 failures): share of true mechanisms mentioned | ✅ |
| Uncertainty communication | Required caveats present for borderline p, multi-mode, FN-risk, "association ≠ causation" | ✅ rule-based |
| **Consistency** | Agreement of mechanism and action across *r* repeats; narrative similarity | ✅ |
| **Evidence-following under perturbation (R1)** | % of perturbed packets where the report follows the supplied evidence vs reverts to its prior | ✅ |
| Latency, tokens, GPU time | Per report (GPU type logged) | ✅ |
| Length and readability | Words, sentences, a readability index | ✅ **Descriptive only.** Not a usefulness claim |

*Not used (D3):* human ratings, and LLM-as-judge scores (they cannot be validated without a human reference).

**Statistics:**
- McNemar for paired binary outcomes (e.g., correct mechanism, E5 vs E1).
- Wilcoxon signed-rank for paired per-case scores (e.g., faithfulness, E5 vs E0).
- Holm correction for multiple comparisons; bootstrap CIs.
- The H3 margin is pre-registered in the notebook before the test run.

### H.5 Rigor checklist
- Mode flags are never features; calibration and thresholds are fit on training out-of-fold data only.
- Prompts, cards and the case list are **frozen before** running on the test set.
- All prompts, model repo ids + commit revisions, library versions, GPU type, seeds, outputs and verifier logs are saved.
- Offline results only. **No claims of reduced downtime, cost or improved safety** beyond the simulated expected cost under stated assumptions.

---

## I. Implementation roadmap (for Stage 2; not started)

| Phase | Work | Output | Priority |
|---|---|---|---|
| P0 | Replicate the paper's binary pipeline (GB/RF/LGBM, calibration, cost threshold) on its exact split protocol | Replication table vs paper; notes on L8 discrepancies | Must |
| P1 | Mechanism heads + random vs blocked validation, with CIs | Per-mechanism results | Must |
| P2 | TreeSHAP, grouped SHAP, attribution–mechanism agreement, stability | Explanation-validity results | Must |
| P3 | Evidence-packet schema + cited knowledge cards + output schema + verifier; pre-register the H3 margin | Frozen artifacts | Must |
| P4 | Choose and freeze the open-weight model; pilot ~20 cases on Colab to measure throughput | Model id + revision, run budget | Must |
| P5 | Run E0–E5, A1, R1, S1 on the frozen case set | Report corpus + logs | Must |
| P6 | Automatic metrics, statistics, figures, error analysis (FN cases, multi-mode, TWF) | Paper-ready results | Must |
| P7 | Optional: second, smaller open-weight model for sensitivity | Extension | Could |

**Notebook layout [Recommendation]:** one Colab notebook with clearly separated sections:
- **Part A (P0–P3, CPU runtime):** writes the case set and evidence packets to Google Drive.
- **Part B (P4–P5, GPU runtime):** reads the packets and generates reports.
- **Part C (P6, CPU runtime):** evaluation.

Each part reloads cached artifacts, so a GPU session is spent only on generation.

**Libraries:**
- ML and XAI: pandas, numpy, scikit-learn, LightGBM/XGBoost, shap, scipy/statsmodels, matplotlib.
- Output validation: `pydantic` or `jsonschema`.
- LLM: `transformers`, `accelerate`, `bitsandbytes` (4-bit), `huggingface_hub`.
- Optional: a constrained-decoding library for JSON.

**Compute:** ML and SHAP are CPU-only. The LLM workload under the run plan (§H.3) is about 250 cases × 8 conditions once (greedy), plus 250 × 2 × 5 consistency repeats, minus the R1/S1 subsetting. That is **≈ 4–5k generations** of ~300–400 output tokens. With 4-bit, batched generation on a 16 GB Colab GPU this is expected to take several GPU-hours across multiple sessions. The P4 pilot replaces this estimate with a measured one.

**Colab practicalities:**
- **Sessions disconnect.** Append each output to a JSONL file on Drive immediately, and make runs resumable by skipping completed case × condition IDs.
- **GPU type isn't guaranteed.** Log it, and keep the batch size configurable.
- **Never paste the Hugging Face token into the notebook.** Use Colab Secrets. With an ungated model, no token is needed at all.
- Fix seeds and use greedy decoding for main runs. Record `transformers` and `bitsandbytes` versions, since quantized outputs can differ across versions.
*(Deliverable J, the paper outline, is deferred to Stage 3.)*

---

## K. Risks, open questions, and decisions needed

### K.0 Decision log

**21 October 2026, team decisions**

| # | Decision | Choice | Consequences applied in this document |
|---|---|---|---|
| D1 | Research direction | **Primary (§E.1): verifiable, mechanism-aware LLM maintenance reports** | Alternatives A/B become future work |
| D2 | LLM setup | **Open-weight model from Hugging Face, run on a Colab GPU** | §F.3 LLM row, §I compute and Colab practicalities. No hosted API. An optional second open-weight model replaces the API comparison |
| D3 | Human evaluation | **None** | All report metrics are automatic. No clarity, usefulness or trust claims. LLM-as-judge dropped, since it cannot be validated without humans. H3 reframed (§G.4). Knowledge cards rest on **citations only** (§F.4) |
| D4 | Scope | **Core + temporally blocked validation** | Look-ahead / early-warning analysis moved to future work (§H.1) |
| D5 | AIIE 2026 CFP | **To be obtained from the instructor** | Format-dependent choices stay open (§K.1) |
| D6 | H2 reframing | **H2a validity vs chance + H2b discriminability vs mechanism heads; grouped vs raw SHAP moved to ablation A1** | §G.3–G.6, §H.2, §H.3 A1 row, gap table G3 |
| D7 | H3 non-inferiority margin | **APPROVED (21 Oct 2026): 5 percentage points**, before any test-set generation. P3 artifacts locked (manifest v1, sha256 `1e4a880b…`); prompts and model are frozen later, in P4.7, after the training-only pilot | Decision rule: upper bound of the 95% paired bootstrap CI of (E0 − E5) < 5 pp, separately for numeric fidelity, evidence faithfulness and mechanism correctness. With E0 correct by construction, n = 250 tolerates ≤ 6 E5 errors and n = 63 tolerates ≤ 1. Alternatives: 2 pp (near-perfection required) or 10 pp (weak claim). See `artifacts/p3_frozen/preregistration.json` |
| D8 | Run plan (4 Nov 2026) | **The team runs `colab_package/` on Colab and shares the results; then a 2–3 page conference paper and a presentation are written from them** | The 20-page draft becomes source material. `colab_package/2_LLM_Evaluation_GPU.ipynb` adds P5 and P6. It freezes the model and prompts automatically when the pre-specified selection rule is met and the pilot E5 pass rate is at least 70% (safety stop otherwise). Metric computation details, such as invalid reports counting as failures, are fixed in `ANALYSIS_PLAN` and saved in the freeze record before any test report is written |
| D9 | Run scope after pilot speed (4 Nov 2026) | **Run on Kaggle (one account); core comparison first** | The Colab pilot took 26–80 s per report, so the 4,200-report plan would have needed about 58 hours. Order is now E5, E1, E4, R1, E3, E2, A1, S1, then repeats reduced to 3 runs on 50 alarms (§H.3 allows adjusting repeats to the GPU budget; the paper must report this). H1 and H3 need only E5 and E1 complete. Prompts are unchanged, so the pilot stays valid (superseded by D10). On screening, Qwen2.5-7B was selected (100% schema-valid, 53% verifier pass on E4); Granite reached 83% schema-valid and 0% pass |
| D10 | Prompt revision after the first pilot (4 Nov 2026) | **Prompts and the layout of what the LLM reads were revised on training-only pilot cases, and the pilot runs again before the freeze.** No test report existed. Packets, schema, cards, verifier, case set and margin are unchanged | First pilot (Qwen2.5-7B, 30 cases per condition; mechanism correctness on 18 alarms): E1 3/18, E3 18/18, E4 13/18 (all 5 PWF cases named HDF), E5 16/18. Other causes of failure: evidence factors outside the allowed list, actions outside the listed mechanisms' cards, unlisted mechanisms named in the text. Changes: copy the model's mechanism ranking in order; list allowed evidence factors per packet; exact caveat conditions; low/high wording tied to the training percentile; compact JSON shape instead of the full schema in the prompt; citations left out of the LLM's view, cards in ranking order, the case's evidence last; E1 may use engineering knowledge and must list no mechanism when it raises no alarm. New safety stop: E5 must name at most 1 wrong mechanism on the 18 pilot alarms. New exploratory measure, outside the verifier and the hypotheses: wrong low/high wording (the first pilot had it in 5 of the 23 E5 reports that passed). The paper must report this revision and the first-pilot finding. First pilot and its prompts are archived in `pilot_v1_archive/` |
| D11 | Two-GPU generation settings (4 Nov 2026) | **Batch size 4 (retries 2); no `expandable_segments`; no GPU cache clearing while workers run; a failed GPU hands its work to the other** | The first Kaggle T4 x2 run ran out of memory at batch size 8 on both GPUs, then crashed with `CUDA error: an illegal memory access` at `torch.cuda.empty_cache()`, called while the other GPU's worker was running. The run ended during its first chunks of the model screen, and the cause is inferred, not confirmed. These settings do not affect what is measured. Greedy reports do not depend on which GPU writes them. With two workers, `torch.manual_seed` is process-wide, so sampled repeats cannot be reproduced exactly from their logged seeds; the paper should not claim otherwise |
| D12 | Second prompt revision (5 Nov 2026) | **The LLM now reads only the parts of each locked packet that apply to the case, and writes a fixed short explanation. E5 runs first in the pilot.** No test report existed. Packets, schema, cards, verifier, case set, margin and the 70% and 17-of-18 safety stops are unchanged | Second pilot (Kaggle T4 x2, 2.5 hours): Granite beat Qwen on the fixed rule (E4 verifier pass 20/30 vs 11/30), then E5 passed 20/30, just below the 70% stop. Strict counts for E5, with invalid reports as failures: mechanism 17/18, numbers 27/30, evidence 15/18, all short of what H3 tolerates. Half of the 10 failures were no-alarm cases with long explanations. All numeric errors came from copying `1000` out of a reading's name. Granite listed all 5 caveats on every valid report, which the verifier cannot see, because it only checks for missing ones. Changes: fixed no-alarm report; three-sentence alarm explanation that gives values and percentiles instead of low/high words; one evidence item; only the listed mechanisms' cards fetched (matching the abstract's deterministic retrieval); vocabulary narrowed to what applies, including caveats; digits removed from one reading's name and unit; specific hints in E5 retries. Pilot mechanism correctness now counts invalid reports as wrong, as the analysis plan already did. New exploratory measure: extra caveats. **Consequence for the paper:** in conditions with model output, the LLM mostly copies structured fields fixed by code and writes the explanation, so H3 tests whether it stays faithful, not whether it can diagnose. E1 is the only test of its own diagnosis. Report all three pilots. Second pilot archived in `pilot_v2_archive/` |

**Stage 2 findings that update this plan** (notebook `PdM_LLM_Stage2.ipynb`, P0–P1, 21 Oct 2026)
- **The replication is exact** with the paper's library versions and `CalibratedClassifierCV(cv=5)` (unshuffled folds): 44,250 cost, −37.2% vs the default threshold, −87.0% vs run-to-failure. This confirms L8: Table 11's default row mixes the tuned and untuned models.
- **New limitation, L10:** the 37.2% headline depends on one calibration fold assignment. Across 10 shuffled assignments the reduction averages 32.4% (range 24.5–36.2%).
- **HDF is a single-episode artifact:** 108 of the 115 HDF failures fall in UDI 4,001–5,000, and none fall in the last 20% of rows. HDF cannot be evaluated under the temporal hold-out, so **the LLM report case set is drawn from the random split** (§H.3).
- **TWF is essentially unpredictable per process** (test PR-AUC 0.035). TWF results are always reported separately.
- **The mechanism heads' top-1 mechanism is a true mode** for 97% of test failures and 100% of true-positive alarms. The evidence packet carries ranked head probabilities, not a 0.5 cut-off.
- **P2: the paper's SHAP results replicate,** including its Fig. 10b case (UDI 4852: p = 0.901, TempDiff +4.68, RotSpeed +3.85).
- **H2a is supported:** the top-1 SHAP feature is a governing variable of the true mechanism for 98.4% of true-positive alarms (62/63), against 36.7% by chance (p < 0.001).
- **H2b is partly supported.**
  - Reading only the top feature recovers the mechanism for 92.9% vs 100% for the heads (+7.1 pp, CI +3.2 to +12.7). TWF falls to 50% because ToolWear is shared with OSF.
  - Reading the whole attribution pattern (98.4%) is not significantly different from the heads.
  - This keeps explicit head probabilities in the packet (E2) and makes E2-vs-E3 informative.
- **The top-1 driver is only moderately stable across refits** (84% agreement; HDF 71%), which is relevant to consistency and A1.

### K.1 Still open
1. **AIIE 2026 official call for papers** (owner: team, from instructor). Public searches found **no listing** for "AIIE 2026 / International Conference on AI and IoT for Engineering". NED's IEEC 2026 (April 2026, https://ieec.neduet.edu.pk/ieec_drupal/ieec2026) is the closest NED event.
   - We need: page limit, template (e.g., IEEE two-column), abstract and full-paper deadlines, abstract-proposal format, review type, and any LLM-use disclosure policy.
   - Until then we assume nothing about format. **Not blocking Stage 2.**
2. **Competitor full text** (owner: team). Hosseini, Rožanec & Mladenić (2026) is now identified as SSRN 6592801 (doi:10.2139/ssrn.6592801); only its abstract is accessible to us (re-checked 3 Nov).
   - **Update, 3 Nov 2026:** its abstract states it assesses LLM output with a two-tier metrics-based assessment and an LLM-as-Judge protocol, on AI4I-2020 and Azure-PM. G1 therefore narrows, as anticipated below: the paper positions on independent ground-truth scoring, a code-based verifier and a pre-specified non-inferiority test against a template, and it makes no "no quantitative evaluation exists" claim.
   - Options: university library / SSRN account, or email the authors (Jožef Stefan Institute) for the preprint.
   - Also run a Scopus or Google Scholar query: `"AI4I" AND ("large language model" OR LLM OR GPT)`.
   - If that paper already reports quantitative faithfulness or hallucination metrics on AI4I, G1 narrows and we lean harder on R1, the verifier and the template comparison.
   - **Must be resolved before Stage 3 (writing). Not blocking Stage 2.**
3. **Cite-check** (owner: Claude, at the start of Stage 3). Every ◐ reference in §D.3 is opened and verified before it appears in the paper; anything that cannot be verified is dropped.

### K.2 Methodological risks
| Risk | Severity | Mitigation |
|---|---|---|
| Synthetic data → limited external validity | High | Frame AI4I as a **controlled testbed with known failure physics**; state explicitly that real-plant generalization is untested; optional future work on a real dataset |
| Overlap with Hosseini et al. (2026) or other unseen work | High | Read full text before finalizing claims; position on evaluation (G1), not pipeline |
| Reviewer: "LLM is just a wrapper" | High | Template baseline (E0) and LLM-only baseline (E1), ablations (E2–E5), and a verifier. The contribution is the **evaluation protocol and grounding design**, not "using an LLM" |
| Circular evaluation (rules known) | Medium | Thresholds are never given to the model or the LLM; sensitivity condition S1 (§F.5) |
| Few positives per mechanism (TWF ≈ 9 in test) | Medium | Repeated CV/bootstrap CIs; report TWF separately as stochastic |
| RNF / 27 noisy labels | Low | Exclude RNF from mechanism heads; report the 9 unexplained failures separately |
| LLM nondeterminism and version drift | Medium | Pin model version, temperature 0 for main results, repeats for consistency, log everything |
| Template baseline may beat LLM on faithfulness | Medium (scientific) | That is a legitimate finding. Without human evaluation we cannot show the LLM's communication benefits, so the paper frames the LLM's *risks* and the grounding needed to control them; the template is the safe fallback |
| No human evaluation (D3) | Medium–High | Reviewers may ask "is it useful to engineers?" State it as a limitation and future work. Keep every claim to automatic, ground-truth-based metrics |
| Action mapping validity | Medium | Cited cards only (no reviewer, D3); we evaluate *appropriateness* relative to the cited mapping, not real-world effectiveness |
| Colab limits (disconnects, GPU quota, varying GPU type) | Medium | Resumable runs with Drive checkpoints, pilot-based run budget, repeats limited to E1/E5 |
| Open-weight model too weak at JSON / instruction following | Medium | Schema validation + retry; constrained decoding as fallback; choose the model in the P4 pilot on validation cases, never on the test set |
