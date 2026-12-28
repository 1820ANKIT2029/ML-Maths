# 07.3d · Reinforcement Learning from Human Feedback

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Note](../notes/22_rlhf.md) · [Lecture](../lectures/22_rlhf.md) · [Notebook](../notebooks/22_rlhf.ipynb)

**Syllabus coverage.** RLHF

## 1. How does a preference between two responses become a training signal?

RLHF can start with supervised responses, learn a reward from human comparisons, then optimize a response policy while controlling drift from a reference model.

![human rankings → reward model → policy update → held-out comparison](../diagrams/22_rlhf.svg)

Collect rankings for responses to the same prompt, fit a scalar reward model and update a policy using the learned score and a reference penalty. Evaluate fresh responses with independent raters.

## 2. From the model to the equation

| Symbol | Meaning and shape |
|---|---|
| $H$ | responses by d feature matrix |
| $w$ | reward coefficients |
| $r$ | response scores |
| $\pi,q$ | policy and reference probabilities |
| $\beta$ | positive drift penalty |
| $a,b$ | candidate response indices |
| $L_{\rm pair}$ | negative log likelihood of preferring a over b |
| $\sigma$ | logistic sigmoid |

$$
r=Hw,\qquad p(a\succ b)=\sigma(r_a-r_b),\quad L_{\rm pair}=-\log p(a\succ b)\tag{1}
$$

The logistic probability compares two scores for one prompt. For a fixed reward maximize expected reward minus $\beta D_{\rm KL}(\pi\Vert q)$. Differentiating in $\pi_i$ under a sum constraint yields $r_i-\beta(\log(\pi_i/q_i)+1)$ equal to a common constant.

$$
\pi_i^*=\frac{q_i\exp(r_i/\beta)}{\sum_j q_j\exp(r_j/\beta)}\tag{2}
$$

Exponentiate and normalize. To verify global optimality let $Z=\sum_j q_j e^{r_j/\beta}$. Substituting $\log\pi_i^*=\log q_i+r_i/\beta-\log Z$ rewrites the objective as $\beta\log Z-\beta D_{\rm KL}(\pi\Vert\pi^*)$. With a positive reference on a finite response set and $\beta>0$, the divergence vanishes only at the unique optimum. A shared neural policy can only approximate it. Recheck human preferences to detect reward exploitation.

## 3. A worked example

Use **Responses** as the left matrix and **Reward weights** as the right. Predict the shape of **Rewards** and compute the top-left entry.

![Responses times Reward weights gives Rewards](../diagrams/matrix/22_rlhf.svg)

$$
\begin{bmatrix}1&0\\0&1\\1&1\end{bmatrix}\quad\times\quad\begin{bmatrix}2\\-1\end{bmatrix}=\begin{bmatrix}2\\-1\\1\end{bmatrix}\tag{3}
$$

The first entry is $(1)(2) + (0)(-1)=2$. The first and third replies differ by one reward unit. The first wins with probability $\sigma(1)$.

## 4. Can preference labels identify absolute reward?

Adding any prompt-specific constant cancels in both the pairwise difference and the normalized policy.

### What reward gap doubles the reference odds?

Divide two optimal probabilities to get $\pi_i^*/\pi_j^*=(q_i/q_j)e^{(r_i-r_j)/\beta}$. A reward gap of $\beta\log2$ multiplies the odds by two regardless of the other alternatives.

## 5. Modeling choices and cost

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| KL penalty | reference adherence | reward exploitation | little adaptation |

**Strength.** People can compare responses without assigning calibrated scores.

**Assumptions and limitations.** Preference data may represent only one annotator population.

**Time and space.** Scoring $n$ fixed feature rows takes $O(nd)$ work and $O(n)$ output space.

## 6. Experiment

Solve the finite policy optimum for different penalty strengths and compare expected reward with KL drift.

<details>
<summary>Interpret the diagnostic</summary>

As the penalty grows the policy should approach the reference distribution.

</details>

## 7. Problem set

1. Can preference labels identify absolute reward?
2. Use **Responses** as the left matrix and **Reward weights** as the right. Predict the shape of **Rewards** and compute the top-left entry.
3. Solve the finite policy optimum for different penalty strengths and compare expected reward with KL drift.

[Open the problem set](../notebooks/22_rlhf.ipynb) · [Direct Preference Optimization](../notes/23_dpo.md) · [PPO for RLHF](../notes/24_ppo_rlhf.md)

Further reading · [Training Language Models to Follow Instructions with Human Feedback](https://arxiv.org/abs/2203.02155)
