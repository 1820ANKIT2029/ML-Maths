# 05.1i · Contextual Bandits

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Study note](../notes/09_contextual_bandits.md) · [Full lecture](../lectures/09_contextual_bandits.md) · [Problem set](../notebooks/09_contextual_bandits.ipynb)

### 1. The Big Picture (What & Why)

**How should the best action depend on the current customer?**

Two offers appeal to different shoppers. A single global ranking hides this preference even when customer context is available before the choice.

- **What is it?** A contextual bandit conditions an immediate reward decision on features and sees feedback only for the selected action.
- **Why use it?** Ordinary bandits average over users who may need opposite decisions.
- **Real-world analogy.** Choose a menu based on dietary preferences.
- **Best used for.** Recommendations with limited feedback and negligible carryover.

### 2. How It Works (Intuition & Algorithm)

1. Build one regularized least-squares system per action.
2. Score predicted reward plus directional uncertainty.
3. Update the chosen arm using the observed pair.

### 3. Visual / Diagram

~~~text
observe features
   |
   +--> score actions
   |
   +--> select one
   |
   +--> update selected model
~~~

![observe features → score actions → select one → update selected model](../diagrams/09_contextual_bandits.svg)

### 4. The Math (Normal Form & Core Equations)

| Symbol | Meaning and shape |
|---|---|
| $x$ | d-vector of context |
| $X_a,y_a$ | rows and responses observed for arm a |
| $V_a$ | regularized d by d Gram matrix |
| $w_a$ | reward coefficients |
| $\lambda,c$ | ridge and optimism strengths |

$$
V_a=\lambda I+X_a^\top X_a,\qquad \hat w_a=V_a^{-1}X_a^\top y_a\tag{1}
$$

$$
a_t=\arg\max_a[x^\top\hat w_a+c\sqrt{x^\top V_a^{-1}x}]\tag{2}
$$

Minimize $\|y_a-X_aw\|^2+\lambda\|w\|^2$. The gradient is $2(V_aw-X_a^\top y_a)$. For $\lambda>0$ and nonzero $z$, $z^\top V_a z=\lambda\|z\|^2+\|X_a z\|^2>0$, so the zero of this gradient uniquely minimizes the objective. Take $c\ge0$. If the true coefficient error $e$ satisfies $e^\top V_a e\le c^2$, insert $V_a^{-1/2}V_a^{1/2}$ in $x^\top e$ and use Cauchy–Schwarz.

$$
|x^\top e|\le c\sqrt{x^\top V_a^{-1}x}.\tag{3}
$$

The bonus is large in poorly sampled directions. The update adds $xx^\top$ to $V_a$ and $xR_t$ to the right side.

#### Worked example

Find entry $(1,1)$ of **Reward scores** by pairing the first row of **Context rows** with the first column of **Arm coefficients**. Predict the output shape first.

![Context rows times Arm coefficients gives Reward scores.](../diagrams/matrix/09_contextual_bandits.svg)

$$
\begin{bmatrix}1&1\\1&-1\end{bmatrix}\quad\times\quad\begin{bmatrix}1/2&3/10\\2/5&-1/5\end{bmatrix}=\begin{bmatrix}9/10&1/10\\1/10&1/2\end{bmatrix}\tag{4}
$$

The first entry is $(1)(1/2) + (1)(2/5)=9/10$. The first user prefers arm one by .8 and the second prefers arm two by .4. Each row needs its own maximum.

**Key assumptions.** Contexts are observed before acting. Rewards are approximately linear with well-behaved noise.

### 5. Key Hyperparameters & Trade-offs

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Bonus scale | exploration | locks in errors | overexplores |
| Ridge | initial precision | unstable solve | biased coefficients |

**Strengths**

- Personalized choices
- Direction-specific exploration

**Weaknesses**

- Needs context coverage
- Linear misspecification

**Time and space.** For $K$ arms store $O(Kd^2)$. Direct solves cost $O(Kd^3)$ per round. Cached coefficients permit greedy scoring in $O(Kd)$.

### 6. Practical Checks & Companion Notebook

**Experiment.** Compare LinUCB with a fixed global arm on alternating contexts. Keep unobserved payoffs outside the update.

**Sanity check.** The evaluator knows both expected scores. The fitted models see only the selected binary reward.

[Open the problem set](../notebooks/09_contextual_bandits.ipynb)

### 7. Interview / Exam One-Liners & Connections

**Common mistake.** Missing feedback on the other arms is not a negative label.

**Self-test.** Why can pulling one arm many times leave its bonus large for a new user?

<details>
<summary>Worked solution</summary>

Repeated features $(1,0)$ update only the first diagonal entry. For a query $(0,1)$ the squared uncertainty stays $1/\lambda$ regardless of the number of such pulls.

</details>

**Related topics.** [Multi-Armed Bandits (stationary & non-stationary)](../notes/08_multi_armed_bandits.md) · [Offline RL (Batch RL)](../notes/40_offline_rl.md)
