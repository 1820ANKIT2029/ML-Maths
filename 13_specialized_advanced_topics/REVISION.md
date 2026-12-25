# Module 13 · Revision guide

[Topic index and notebooks](README.md)

## Notation

| Symbol | Interpretation |
|---|---|
| $n,d,h,c$ | Examples, input dimension, representation dimension and classes |
| $X\in\mathbb R^{n\times d}$ | One input per row, with row i equal to $x_i^\top$ |
| $Y\in\mathbb R^{n\times c}$ | One response per output, or a one-hot class matrix for classification |
| $W^\top,I_d$ | Matrix transpose and identity of order d |
| $\mathbf1_k,e_j$ | Length k vector of ones and coordinate vector with a one at j |
| $\operatorname{diag}(v)$ | Matrix with vector v on the diagonal and zeros elsewhere |
| $A\odot B$ | Elementwise product of equal-shaped arrays |
| $\|v\|_2^2,\|A\|_F^2$ | Sum of squared entries for a vector and a matrix, respectively |
| $\nabla L,H$ | Loss gradient and matrix of second derivatives, the Hessian |
| $\eta,\lambda$ | Learning rate and penalty strength, with scaling defined in each lesson |
| $S,Q$ | Labeled support set used to adapt and separate query set used to assess adaptation |

For a score vector z, softmax gives $p_j=\exp(z_j)/\sum_k\exp(z_k)$. Applied to a matrix it normalizes each row. Every row sums to one. For stable calculation, subtract the largest score from every entry in its row. This divides numerator and denominator by the same positive constant.

## Which question are you answering?

| Learning setting | What changes? | What must evaluation preserve? |
|---|---|---|
| [Transfer](notes/01_transfer_learning.md) | A source representation is reused | Same target examples for transferred and scratch models |
| [Domain adaptation](notes/02_domain_adaptation.md) | The input or label distribution changes | Fresh target observations and an explicit shift assumption |
| [Multi-task](notes/03_multitask_learning.md) | Several objectives share parameters | Per-task scores alongside the weighted total |
| [Meta-learning](notes/04_meta_learning.md) | Training optimizes how a learner adapts | Held-out tasks and separate support and query examples |
| [Few-shot](notes/05_few_shot.md) | Only K labels per new class | Many representative episodes at fixed ways and shots |
| [Zero-shot](notes/06_zero_shot.md) | Descriptions connect unseen labels to inputs | Disjoint classes and a declared set of competing labels |
| [One-shot](notes/07_one_shot.md) | A single support example represents each class | Independent references and queries |
| [Active](notes/08_active_learning.md) | The model chooses labels to acquire | Equal annotation budgets with an independent test population |
| [Online](notes/09_online_learning.md) | Feedback arrives after each prediction | Chronological scoring before the update |
| [Continual](notes/10_continual_learning.md) | Successive tasks can overwrite old skills | Repeated testing of earlier tasks |
| [Curriculum](notes/11_curriculum_learning.md) | The schedule controls exposure | Same optimization budget and common validation set |
| [Federated](notes/12_federated_learning.md) | Separate sites compute local updates | Client-level and pooled scores with stated weighting |
| [Self-play](notes/13_self_play.md) | The opponent evolves | Historical opponents and best-response tests where feasible |

Several settings can apply simultaneously. A hospital group could train a shared representation across sites, transfer it to a new site and request labels for the most uncertain examples. Those three choices address data location, initialization and label acquisition separately.

## Worked comparison · One matrix, three interpretations

Suppose two examples have features $x_1=(1,0)^\top$ and $x_2=(1,2)^\top$, labels 1 and 3, and current weights zero. Write the half squared loss for each example as $\ell_i$. Its gradient at w is $(x_i^\top w-y_i)x_i$. Stack the gradients as columns.

$$
G=[\nabla\ell_1,\nabla\ell_2]=
\begin{bmatrix}-1&-3\\0&-6\end{bmatrix},
\qquad
w^+=w-\eta Ga.
$$

With learning rate 0.1, changing the averaging vector a changes the step.

| Choice of a | Resulting weights | Interpretation |
|---|---|---|
| $(0.5,0.5)^\top$ | $(0.2,0.3)^\top$ | Both examples count equally |
| $(0.25,0.75)^\top$ | $(0.25,0.45)^\top$ | The second case represents more target mass |
| $(1,0)^\top$ | $(0.1,0)^\top$ | Only the first case has entered the curriculum |

If the two columns are instead gradients of two **site means**, weights 0.25 and 0.75 reproduce a single federated round for sites with 25 and 75 records. This equivalence relies on computing both gradients at the same initial parameters. After several local steps the gradients generally refer to different parameters.

## Worked comparison · Support, query and task

A five-way two-shot episode with ten queries per class contains ten support labels and fifty query examples. At meta-training time, a learner may use query labels for the outer update. On a held-out evaluation task, the learner adapts using only the ten support labels. Reveal the fifty query labels for scoring after predictions are fixed.

- **One-shot** reduces the support set to five labeled examples.
- **Zero-shot** removes those examples and requires another link to the class names, such as semantic attributes.
- **Meta-learning** describes the training objective across tasks. Either one-shot or few-shot episodes can be used to train a meta-learner.

## Closed-book checks

1. Two clients contribute 10 and 90 examples. Their mean losses are 0.6 and 0.2. What do equal-client and equal-example averages measure?
2. An online predictor observes a new label, updates, then reports a loss on the same example. What exactly did it measure?
3. A row player in matching pennies faces a uniform opponent but always plays the first action. Is the pair at equilibrium?
4. A two-class classifier assigns 0.99 probability to the wrong class for most of a new region. What can entropy sampling miss?

<details>
<summary>Worked answers</summary>

1. The mean for a uniformly sampled client is 0.4. A uniformly sampled example has mean loss $0.1(0.6)+0.9(0.2)=0.24$.
2. It measured post-update fit. Record the original prediction to estimate the loss a live decision would have incurred.
3. No. The row player currently earns zero, but the column player can force a row payoff of minus one. The best-response gap is one.
4. Confident errors have low entropy. The learner can ignore the entire region. A small random exploration budget or coverage constraint can reveal it.

</details>
