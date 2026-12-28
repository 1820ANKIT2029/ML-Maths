# Writing a mathematical ML lesson

[Study plan](ROADMAP.md) · [Practice generator](tools/PRACTICE.md) · [Project brief and experiment record](projects/README.md)

Begin with a question that has a testable answer. A useful lesson leaves the reader able to derive one result, implement it, detect a plausible error and predict what changes if an assumption fails.

## Give each file a job

| File | Reader's task | What to include |
|---|---|---|
| `notes/NN_topic.md` | Retrieve the idea quickly | One decision, a map of symbols and shapes, the key equation, a small example, conditions and a failure mode |
| `lectures/NN_topic.md` where used | Justify the difficult step | A proof with its assumptions, an alternative derivation, or a counterexample to a tempting generalization. Link to the note for the recap. |
| `notebooks/NN_topic.ipynb` | Make and test a prediction | A prompt and givens before the solution, an implementation, an independent check and an experiment changing one assumption |
| `REVISION.md` | Recall and choose | A mixed problem with delayed answers. Ask which method wins, why, and what observation would change the choice. |
| Project brief | Design an experiment | Data, constraints, a baseline, an acceptance criterion and room to choose a model. Put the reference solution in a separate notebook. |

A combined lesson can have a short reference section followed by a proof. Keep shared calculations consistent across notes, diagrams and code. A second explanation should give the reader a new way to test the claim.

## State the mathematical contract

- Define the independent unit, information available at prediction time, data distribution, input and output spaces, hypothesis class and objective where applicable. Separate population risk from its sample estimate.
- Give every symbol a shape or domain. Declare row versus column orientation, logarithm base, reduction over examples and outputs, regularization strength, units and intercept treatment.
- State the result with its quantifiers and assumptions. Show the pivotal algebra and the reason each operation is valid. Distinguish a necessary condition from a sufficient one. Identify what remains unique under rank deficiency or ties.
- Use a hand-computable example with unequal dimensions. Report intermediate values as well as the final answer. Check a boundary where a hidden assumption breaks.
- Give time and memory costs in named dimensions. Identify a numerical failure and a way to detect it. Distinguish computational cost estimates from measurements.

### Example of an independent check

For $J(w)=\|y-Xw\|^2/(2n)+\lambda\|w\|_1$, put $r=y-Xw$. Differentiating the smooth term gives $-X^\top r/n$. The subgradient of $|w_j|$ at zero is $[-1,1]$. By convexity, a candidate minimizes $J$ exactly when

$$
X_j^\top r/n=\lambda\,\operatorname{sign}(w_j)\quad(w_j\ne0),
\qquad |X_j^\top r/n|\le\lambda\quad(w_j=0).
$$

After implementing [coordinate descent](03_supervised_learning/notebooks/03_lasso_regression.ipynb), recompute the residual from the original matrix. Verify both conditions numerically. Duplicate every row to expose a missing factor of $n$. A check that simply repeats the thresholding update may share the same error.

## Match the experiment to the claim

| Kind of evidence | Minimum useful test | Limit to state |
|---|---|---|
| Identity or proof | Compare two independent calculations and include a boundary case. | Finite examples cannot prove a universal statement. |
| Mechanism | Change one input or component with all else fixed. Predict an invariant or a direction of change. | A working toy case establishes behavior under its chosen assumptions. |
| Fitted model | Fit preprocessing within training folds. Choose on validation data and compare against a baseline on untouched cases. | State the split, sampling unit, randomness and uncertainty before generalizing. |
| System simulation | Specify state, timeline, arrivals and an operating rule. Test a benign case and a failure case. | A simulation depends on its event and cost assumptions. Deployment needs measurements. |

For stochastic comparisons, record the seeds, per-run values, paired differences and a measure of variation. Use group splits, time cutoffs or held-out edges where the task requires them. Put every supervised transformation, including feature selection, inside its training fold.

## Leave room for an independent attempt

1. Give enough data to start, a numerical acceptance test or invariant, and one unsolved change of assumptions. Keep hints and solutions after the prompt.
2. Link the prerequisite and one downstream use. Add a revision question requiring a decision between methods. Revisit it with different numbers.
3. Keep the numbered note and notebook stems identical. Preserve existing cell IDs used by [practice.py](tools/practice.py). When introducing a new lesson structure, update its prompt extraction and examine a generated attempt.
4. Review the proof and worked example. Record the assumptions, calculations and any corrections in the module’s [proof audit](audit/README.md), with one row linked to the note.
5. Run the following checks from the repository root, substituting the relevant notebook path. Inspect the rendered equations and figures separately.

```sh
python tools/check.py
python tools/check_products.py
python tools/practice.py --check
python tools/check.py --run "03_supervised_learning/notebooks/03_lasso_regression.ipynb"
```

A passing run confirms the assertions that were actually written. Review the derivation, the data split and the interpretation of each result independently.
