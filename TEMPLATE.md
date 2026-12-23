# Topic Note & Notebook Standard (`TEMPLATE.md`)

Every topic written in this repository must adhere to this structure so theory, mathematics, and engineering pipelines stay unified.

## 1. Markdown Theory Note (`notes/<nn>_<topic>.md`)

1. **Metadata header**: Module, syllabus ID, prerequisites, key equations at a glance.
2. **Mathematical Problem Formulation**: Input space $\mathcal{X}$, output space $\mathcal{Y}$, hypothesis class $\mathcal{H}$, joint distribution $P$, loss $\ell$, population risk $R(h)$, empirical risk $\hat{R}_n(h)$.
3. **ML Pipeline View (Mathematical Composition)**: Express the end-to-end pipeline as an operator composition fitted strictly on training folds to prevent leakage:
   $$\hat{y}(\mathbf{x}) = \big(\hat{f}_{\theta} \circ \hat{\phi}_m \circ \cdots \circ \hat{\phi}_1\big)(\mathbf{x})$$
   Explicitly note which statistics are estimated from $\mathcal{D}_{\text{train}}^{(k)}$ vs. evaluated on $\mathcal{D}_{\text{val}}^{(k)}$.
4. **Core Theory, Theorems & Derivations**: Complete step-by-step derivations (no hand-waving or skipped algebra). Include regularity conditions, convexity/identifiability, and geometric intuition.
5. **Worked Numerical Example**: Concrete low-dimensional numbers worked step-by-step and cross-checked with Python.
6. **Complexity & Numerical Stability**: Time complexity, space complexity, condition numbers / overflow-underflow considerations.
7. **Assumptions, Diagnostics & Failure Modes**: What breaks, how to detect it statistically, and which alternative to use.
8. **Cross-References & Exercises**: Links to prerequisite/downstream modules and 2–3 proof/coding exercises.

## 2. Companion Jupyter Notebook (`notebooks/<nn>_<topic>.ipynb`)

1. **Title & Math Recap** (concise Markdown cell with core equations).
2. **Pure Math / From-Scratch Implementation** (NumPy — or pure Python where instructive — mirroring the exact equations and variable names from the note).
3. **Worked Example Verification** (asserts notebook output matches the hand-derived values from the Markdown note).
4. **Leak-Free ML Pipeline Example** (uses `sklearn.pipeline.Pipeline`, `ColumnTransformer`, proper CV splitting, and evaluation metrics).
5. **Diagnostics / Ablation** (e.g., conditioning, convergence curves, bias-variance checks, or leakage vs. leak-free comparison).
6. **Summary & Checkpoints**.
