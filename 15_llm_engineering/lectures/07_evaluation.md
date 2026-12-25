# 15.7 · Evaluation and Reliability

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Note](../notes/07_evaluation.md) · [Lecture](../lectures/07_evaluation.md) · [Notebook](../notebooks/07_evaluation.ipynb)

## 1. When should an assistant defer an answer even if it can produce one?

A reliability evaluation measures how often a system is correct, how its confidence relates to correctness and how many requests it can answer at an acceptable risk. A confidence threshold can reduce errors among answered cases while leaving many questions unresolved.

1. Freeze the task definition, rubric, case groups and scoring model.
2. Calibrate or choose the decision threshold on development examples.
3. Report held-out risk, coverage, uncertainty and subgroup behavior jointly.

~~~text
                 decision
               answer   abstain
correct            a        b        possible answer was right
incorrect          c        d        possible answer was wrong

coverage = (a+c)/(a+b+c+d)      risk among answers = c/(a+c)
Only compute conditional risk if at least one answer is given.
~~~

![Evaluation and Reliability · A system can lower its observed error by declining more questions. Always report the denominator.](../diagrams/07_evaluation.svg)

## 2. Mathematical formulation and derivation

| Symbol | Meaning and shape |
|---|---|
| $p$ | n-vector of predicted answer correctness probabilities |
| $y$ | n-vector of binary correctness judgments |
| $M$ | K by n membership matrix for K confidence bins |
| $D$ | diagonal matrix of positive bin counts |
| $u,v$ | bin mean confidence and accuracy |
| $t$ | acceptance threshold |

$$
D=\operatorname{diag}(M\mathbf1_n),\quad u=D^{-1}Mp,\quad v=D^{-1}My,\qquad \mathrm{ECE}=\frac1n\sum_{k=1}^K D_{kk}|u_k-v_k|\tag{1}
$$

Each case belongs to one bin. Drop empty bins before inversion. Expected calibration error (ECE) averages absolute bin gaps weighted by sample frequency. It depends on the bins. A confidence score for whole-answer correctness should be validated against answer judgments. A high next-token probability is not sufficient evidence of answer correctness.

$$
a_i=\mathbf1[p_i\ge t],\quad C(t)=\frac{\mathbf1^\top a}{n},\quad R(t)=\frac{a^\top(\mathbf1-y)}{\mathbf1^\top a},\quad J(t)=\frac{c_ea^\top(\mathbf1-y)+c_d\mathbf1^\top(\mathbf1-a)}{n}\tag{2}
$$

The binary vector a selects answered cases. Coverage C counts the answered fraction and selective risk R is the error fraction among answers. Report risk as unavailable at zero coverage. Choose t on development data by minimizing cost J, with error cost $c_e$ and deferral cost $c_d$. Locked test results estimate performance of that decision.

## 3. A worked example

Multiply **Bin averaging** by **Confidence and truth**. Predict the shape of **Bin summaries** and work out its first entry.

![Bin averaging times Confidence and truth gives Bin summaries](../diagrams/matrix/07_evaluation.svg)

$$
\begin{bmatrix}0.5&0.5&0&0\\0&0&0.5&0.5\end{bmatrix}\quad\times\quad\begin{bmatrix}0.6&1\\0.7&0\\0.8&1\\0.9&1\end{bmatrix}=\begin{bmatrix}0.65&0.5\\0.85&1\end{bmatrix}\tag{3}
$$

The first entry is $(0.5)(0.6) + (0.5)(0.7) + (0)(0.8) + (0)(0.9)=0.65$. Two equally sized bins have mean confidences 0.65 and 0.85 and accuracies 0.5 and one. Both absolute gaps are 0.15. The overall mean confidence and accuracy both equal 0.75, hiding these errors.

## 4. What is the optimal threshold for calibrated probabilities?

Assume an incorrect answer costs $c_e>0$, a correct one costs zero and deferral costs $0\le c_d\le c_e$. The conditional expected cost of answering is the probability of error times its cost.

$$
c_e(1-p)\le c_d\quad\Longleftrightarrow\quad p\ge 1-c_d/c_e\tag{4}
$$

If a wrong answer costs ten and a deferral costs two, answer at probability 0.8 or higher. Miscalibration or case-specific costs can change the empirical decision boundary.

### Why is the Brier score minimized by honest probabilities?

Let the true conditional probability be q. For a proposed probability p, expand the expected squared error over the two possible binary outcomes.

$$
\mathbb E[(p-Y)^2\mid x]=q(1-p)^2+(1-q)p^2=(p-q)^2+q(1-q)\tag{5}
$$

The second term is independent of p. The first vanishes only at the true probability. This is a population property. Small evaluation sets still have sampling noise.

**Does perfect calibration imply strong discrimination?**

No. Predicting the overall success rate for every input can be calibrated in aggregate while providing no ranking information.

## 5. Design choices and computational cost

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Decision threshold | which cases are answered | more risky answers | many useful answers deferred |
| Bin count | calibration resolution | opposite errors cancel | small noisy groups |

**Strengths**

- Makes abstention visible.
- Separates probability quality from decision quality.

**Limitations**

- Reliability can shift with task mix.
- Subjective grading requires agreement checks.

**Time and space.** Binning by index costs $O(n+K)$ work and $O(K)$ aggregate storage. Sorting once and scanning cumulative counts produces a full risk–coverage curve in $O(n\log n)$ time and $O(n)$ space. A fixed threshold costs constant time per scored case.

| Concept | How it works and what to check |
|---|---|
| **1. Benchmark design** | Specify representative tasks, user groups, deployment frequencies and failure severity. |
| **2. Contamination control** | Separate near-duplicates, source families and time periods across training and evaluation. |
| **3. Token likelihood** | Perplexity exponentiates average negative reference log probability. Match tokenization and masking when comparing values. |
| **4. Task success** | Use verifiable results such as exact fields, arithmetic consistency or rubric-defined outcomes. |
| **5. Generation quality** | Evaluate relevance, completeness and instruction adherence with anchored criteria. |
| **6. Factuality and support** | Distinguish real-world correctness from agreement with supplied evidence. |
| **7. Human raters** | Blind the model identity, train reviewers on shared examples and inspect disagreements. |
| **8. Automated judges** | Swap candidate order, monitor verbosity preferences and validate against human decisions. |
| **9. Calibration** | Compare predicted confidence with observed correctness and report bin counts or a proper score. |
| **10. Selective prediction** | Track risk, coverage and deferral burden over thresholds. |
| **11. Robustness and slices** | Inspect language, input length and task subgroups with enough independent observations. |
| **12. Statistical uncertainty** | Use paired differences and resample independent groups. Report intervals alongside mean changes. |
| **13. Release reliability** | Freeze quality floors, service targets and rollback criteria before comparing a proposed release with the baseline. |

## 6. Experiment

### Engineering case

A model answers 90 of 100 requests and makes nine mistakes. A stricter threshold answers 50 and makes two mistakes. Conditional accuracy improves from 90% to 96%, while the number of correct answers falls from 81 to 48. Decide how much a wrong answer costs compared with a deferral before selecting the threshold.

### Lab

Construct a deliberately overconfident synthetic scorer. Choose the threshold by development cost and plot the untouched test reliability and risk–coverage curves.

Check the bin calculation against the worked example. Report risk as unavailable if the policy answers no cases. Separate exploratory test plots from policy selection.

## 7. Problems for review

**1. Why group repeated prompts by their original question?**

<details>
<summary>Worked solution</summary>

Paraphrases share underlying facts and failure modes. Split them together and resample original questions to avoid exaggerated precision.

</details>

**2. Reduce the cost of deferral before opening a fresh evaluation set. What should happen under calibrated scores?**

<details>
<summary>Worked solution</summary>

Deferral becomes more attractive, so the optimal threshold rises and coverage decreases or stays unchanged.

</details>

[Open the problem set](../notebooks/07_evaluation.ipynb) · [Training a Causal Language Model](../notes/02_training.md) · [Adaptation and Fine-tuning](../notes/03_adaptation.md) · [LLM Application Security](../notes/08_security.md)

Further reading · [Language model calibration and uncertainty](https://arxiv.org/abs/2207.05221) · [HELM](https://arxiv.org/abs/2211.09110) · [Model judges](https://arxiv.org/abs/2306.05685) · [NIST · Generative AI profile](https://www.nist.gov/publications/artificial-intelligence-risk-management-framework-generative-artificial-intelligence)
