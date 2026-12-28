# 05.5a · Inverse Reinforcement Learning (IRL)

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Study note](../notes/35_inverse_rl.md) · [Full lecture](../lectures/35_inverse_rl.md) · [Problem set](../notebooks/35_inverse_rl.ipynb)

## 1. Can an expert's choices tell us what the expert rewards?

An expert takes longer routes through quiet streets. The trajectory records the choices but gives no explicit price for time or noise.

Inverse reinforcement learning infers a reward model that makes demonstrations plausible. A reward can support replanning when routes change, whereas copying actions directly may fail on unfamiliar streets.

![record demonstrations → extract features → match expectations → plan with reward](../diagrams/35_inverse_rl.svg)

## 2. Mathematical formulation

| Symbol | Meaning and shape |
|---|---|
| $F$ | one row of feature totals per feasible path |
| $w$ | reward weights |
| $p_w$ | model path probabilities |
| $\bar f_E$ | mean expert feature column |
| $Z$ | normalizing sum |

$$
p_w(\xi_i)=\exp(F_{i:}w)/Z,\quad Z=\mathbf1^\top\exp(Fw)\tag{1}
$$

$$
\max_w\ell=w^\top\bar f_E-\log Z\tag{2}
$$

This finite maximum-entropy illustration assumes equally weighted feasible paths in a deterministic environment. A path score sums its feature rewards. Write $f_i=F_{i:}^\top$. The derivative of $\log Z$ is $\sum_i e^{f_i^\top w}f_i/Z=\bar f=F^\top p_w$. Differentiating $p_i$ gives $p_i(f_i-\bar f)$, so differentiating $\bar f$ gives $\sum_i p_i f_i(f_i-\bar f)^\top=\sum_i p_i f_i f_i^\top-\bar f\bar f^\top$.

$$
\nabla\ell=\bar f_E-F^\top p_w,\qquad \nabla^2\ell=-\operatorname{Cov}_{p_w}(f).\tag{3}
$$

For any direction $u$, $u^\top\nabla^2\ell\,u=-\operatorname{Var}(u^\top f)\le0$. A finite moment match is therefore a global maximum. If a target mean lies on a proper face of the feature hull, strictly positive probabilities on every path cannot attain it at finite weights. With stochastic dynamics a causal formulation must respect which outcomes the policy can influence.

## 3. A worked example

Find entry $(1,1)$ of **Expected features** by pairing the first row of **Feature transpose** with the first column of **Path probabilities**. Predict the output shape first.

![Feature transpose times Path probabilities gives Expected features.](../diagrams/matrix/35_inverse_rl.svg)

$$
\begin{bmatrix}1&0&1\\0&1&1\end{bmatrix}\quad\times\quad\begin{bmatrix}1/5\\3/10\\1/2\end{bmatrix}=\begin{bmatrix}7/10\\4/5\end{bmatrix}\tag{4}
$$

The first entry is $(1)(1/5) + (0)(3/10) + (1)(1/2)=7/10$. Mean features are .7 and .8. With expert mean $(.8,.7)$ the ascent direction is $(.1,-.1)$.

## 4. Can exact feature matching prove we found the true reward?

No. A feature equal to one on every path adds the same constant to every logit. The exponential factor cancels in normalization. More generally any direction $u$ for which $Fu$ is constant leaves all probabilities unchanged.

### Can we solve for weights directly in this example?

For path probabilities $p_1,p_2,p_3$ the target means require $p_1+p_3=.8$ and $p_2+p_3=.7$. With normalization this gives $(.3,.2,.5)$. Compare path three to paths one and two separately.

$$
w_1=\log(p_3/p_2)=\log(2.5),\qquad w_2=\log(p_3/p_1)=\log(5/3).\tag{5}
$$

These ratios remove the partition function. Compare the optimization output with these values. Uniqueness here depends on the chosen features, temperature and path set.

## 5. From the equations to a decision

1. Choose trajectory features and a model of feasible paths.
2. Compare model and expert feature frequencies.
3. Update reward weights and solve the resulting planning problem.

**Conditions.** The expert must have access to the alternatives used for comparison.

**Failure mode.** Unobserved constraints can look like preferences.

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Feature count | reward capacity | missed motives | nonidentifiability |
| Penalty strength | weight shrinkage | divergent fits | missed preferences |

**Strengths**

- Supports replanning
- Interpretable feature weights

**Weaknesses**

- Ambiguous rewards
- Expensive forward planning

**Time and space.** For $M$ paths and $d$ features this enumerated update costs $O(Md)$ time and storage. Scoring one supplied path costs $O(d)$. Planning may dominate.

## 6. Experiment

Fit weights to the expert feature means and track the mismatch. Test an arbitrary constant shift to every path score.

<details>
<summary>Interpret the comparison</summary>

With a fixed temperature and these features, the two path ratios determine the weights. If temperature is also free, scaling both weights and temperature by the same positive constant preserves every probability. A constant per-step reward shift gives a common path offset only for equal total step weights.

</details>

## 7. Problem set

1. Can exact feature matching prove we found the true reward?
2. Find entry $(1,1)$ of **Expected features** by pairing the first row of **Feature transpose** with the first column of **Path probabilities**. Predict the output shape first.
3. Fit weights to the expert feature means and track the mismatch. Test an arbitrary constant shift to every path score.
4. Can we solve for weights directly in this example? Derive the result independently and compare it with section 4.

[Work through the calculations](../notebooks/35_inverse_rl.ipynb) · [Imitation Learning](../notes/36_imitation_learning.md) · [Reward Shaping & Potential-Based Shaping](../notes/05_reward_shaping.md)

Further reading · [Sutton and Barto, Reinforcement Learning](http://incompleteideas.net/book/the-book-2nd.html)
