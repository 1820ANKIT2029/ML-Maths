# 11.4h · Loopy Belief Propagation

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Note](../notes/30_loopy_bp.md) · [Lecture](../lectures/30_loopy_bp.md) · [Notebook](../notebooks/30_loopy_bp.ipynb)

**Syllabus coverage.** Loopy BP

## 1. What happens when messages can travel around a cycle and return to their starting point?

Loopy belief propagation repeats local sum-product updates on graphs containing cycles. It can be fast and accurate, but branches can now share evidence. Even a stable set of messages can produce biased marginal probabilities.

![Loopy Belief Propagation · One direction of a message cycle is shown. Evidence originating at X1 can eventually influence an incoming message to X1. A tree has no such route.](../diagrams/30_loopy_bp.svg)

## 2. Mathematical formulation and derivation

| Symbol | Meaning and shape |
|---|---|
| $\phi_i$ | positive unary evidence column |
| $\Psi_{ij}$ | pairwise potential with i in rows and j in columns |
| $N(i)$ | neighbors of i |
| $m_{i\to j}$ | message over states of j |
| $\eta$ | damping fraction |
| ${\cal N}$ | normalization by component sum |

$$
u_{i\setminus j}=\phi_i\odot\!\!\!\bigodot_{k\in N(i)\setminus\{j\}}m_{k\to i},\qquad \hat m_{i\to j}=\mathcal N(\Psi_{ij}^\top u_{i\setminus j})\tag{1}
$$

The cavity product excludes the immediate reverse message. This avoids instant feedback, yet longer loops remain. A synchronous sweep computes all candidates from the previous sweep. Normalize before mixing so the damping fraction has a consistent scale.

$$
m_{i\to j}^{t+1}=(1-\eta)m_{i\to j}^t+\eta\hat m_{i\to j}^t,\quad b_i=\mathcal N\left(\phi_i\odot\bigodot_{k\in N(i)}m_{k\to i}\right)\tag{2}
$$

Use $0<\eta\le1$ and nonnegative pairwise potentials with positive message normalizers. Stop when the largest entrywise change stays small or a sweep limit is reached. Also examine the undamped residual and check sensitivity to initialization. On small graphs compare with exact enumeration. Damping can reduce oscillation without fixing bias.

## 3. A worked example

Multiply **Pair potential transpose** by **Cavity evidence**. Predict the shape of **Raw message** and compute its top-left entry.

![Pair potential transpose times Cavity evidence gives Raw message](../diagrams/matrix/30_loopy_bp.svg)

$$
\begin{bmatrix}3&1\\1&3\end{bmatrix}\quad\times\quad\begin{bmatrix}3\\1\end{bmatrix}=\begin{bmatrix}10\\6\end{bmatrix}\tag{3}
$$

The first entry is $(3)(3) + (1)(1)=10$. The normalized candidate is (5/8,3/8). Mixing it halfway with (1/2,1/2) produces (9/16,7/16). Both the proposed and damped messages sum to one.

### Why can strong damping give a misleading stopping test?

Subtract the old message from the damped update and take a norm. The change is proportional to the undamped discrepancy.

$$
\|m^{t+1}-m^t\|_\infty=\eta\|\hat m^t-m^t\|_\infty\tag{4}
$$

At damping 0.01 a residual of 0.1 yields a change of 0.001. Inspect the residual before damping when comparing different schedules.

## 4. Does convergence certify exact marginals?

No. It only means the local update equations are approximately satisfied. On a cycle the incoming evidence need not be independent.

### What changes if we delete one edge of a simple cycle?

The graph becomes a tree. After information has crossed its diameter, undamped synchronous messages give exact marginals up to normalization.

## 5. Design choices and computational cost

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Damping fraction | size of each message update | apparently tiny changes | oscillation possible |

**Strength.** Local updates can avoid a large exact elimination table.

**Assumptions and limitations.** Strong coupling and short loops can recycle evidence. Convergence alone is insufficient for correctness.

**Time and space.** For E pairwise edges, K states and T sweeps with cached incoming products, time is $O(TEK^2)$ and message storage $O(EK)$.

## 6. Experiment

Compare synchronous BP with exact binary enumeration on a four-node path and cycle, using identical local potentials.

<details>
<summary>Worked solution</summary>

The tree should agree with enumeration. On the loop compare final message residual with marginal error. They measure different things.

</details>

## 7. Problem set

1. Does convergence certify exact marginals?
2. What changes if we delete one edge of a simple cycle?
3. Compare synchronous BP with exact binary enumeration on a four-node path and cycle, using identical local potentials.

[Open the problem set](../notebooks/30_loopy_bp.ipynb) · [Markov Random Fields](../notes/24_markov_random_fields.md) · [Factor Graphs and Belief Propagation](../notes/28_belief_propagation.md) · [Variational Expectation Maximization](../notes/29_variational_em.md)

Further reading · [Loopy](https://arxiv.org/abs/1301.6725) · [BP](https://people.csail.mit.edu/jrennie/papers/other/kschischang-sumproduct-01.pdf)
