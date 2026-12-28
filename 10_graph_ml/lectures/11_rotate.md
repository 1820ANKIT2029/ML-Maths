# 10.3b · RotatE

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Note](../notes/11_rotate.md) · [Lecture](../lectures/11_rotate.md) · [Notebook](../notebooks/11_rotate.ipynb)

**Syllabus coverage.** RotatE

## 1. How can one relation undo another?

Represent each coordinate as a point in a complex plane. A relation rotates that point while preserving its distance from the origin. Reversing the angle gives an inverse relation, and adding angles composes relations.

![RotatE · With O as origin, the real point 1 maps to the imaginary point i. A second quarter-turn would send it to minus one.](../diagrams/11_rotate.svg)

## 2. Mathematical formulation and derivation

| Symbol | Meaning and shape |
|---|---|
| $h,t$ | complex entity vectors of length d |
| $\theta$ | real relation phases |
| $r_j$ | unit complex multiplier |
| $\mathrm i$ | imaginary unit |
| $R_\theta$ | real rotation for one coordinate |
| $\gamma$ | score offset |

$$
r_j=e^{\mathrm i\theta_j},\quad D=\|h\odot r-t\|_2,\qquad R_\theta=\begin{bmatrix}\cos\theta&-\sin\theta\\\sin\theta&\cos\theta\end{bmatrix}\tag{1}
$$

Expand $(a+\mathrm i b)(\cos\theta+\mathrm i\sin\theta)$. Stacking real and imaginary parts yields the displayed two-by-two block. A block diagonal matrix applies one such rotation per coordinate. The inverse is the conjugate multiplier because $r_j\overline r_j=1$.

$$
s=\gamma-D,\quad p_j=\frac{\exp(\alpha s_j^-)}{\sum_k\exp(\alpha s_k^-)},\quad L=-\log\sigma(s^+)-\sum_jp_j\log\sigma(-s_j^-)\tag{2}
$$

Positive score $s^+$ should be large. For two negatives, $p_j/p_k=\exp(\alpha(s_j^- - s_k^-))$. Increasing the inverse temperature $\alpha\ge0$ increases the relative weight of the higher score. Hold the sampling weights fixed during differentiation. The positive score derivative is $\sigma(s^+)-1$ and the negative derivatives are $p_j\sigma(s_j^-)$.

For a single triple write $z_j=h_jr_j$ and $e_j=z_j-t_j$. Since $\partial z_j/\partial\theta_j=\mathrm i z_j$, differentiating $D^2=\sum_j\overline e_je_j$ gives $\partial s/\partial\theta_j=-\operatorname{Re}(\overline e_j\,\mathrm i z_j)/D$ for $D>0$. At an exact match one may use the zero subgradient of the norm. Parameterizing by phase enforces unit modulus.

## 3. A worked example

Multiply **Quarter turn** by **Points**. Predict the shape of **Rotated points** and compute its top-left entry.

![Quarter turn times Points gives Rotated points](../diagrams/matrix/11_rotate.svg)

$$
\begin{bmatrix}0&-1\\1&0\end{bmatrix}\quad\times\quad\begin{bmatrix}1&0\\0&1\end{bmatrix}=\begin{bmatrix}0&-1\\1&0\end{bmatrix}\tag{3}
$$

The first entry is $(0)(1) + (-1)(0)=0$. The basis vectors become (0,1) and (-1,0). Orthogonality means both still have unit length.

### What error follows from a mismatch in radius?

For one complex coordinate with magnitudes a and b, let the remaining phase difference be $\delta$. Expand the squared modulus of their difference.

$$
D^2=a^2+b^2-2ab\cos\delta\ge(a-b)^2\tag{4}
$$

Even the best angle cannot map radius two to radius five without a residual of at least three.

## 4. Which rotations are their own inverses?

Each coordinate must satisfy $r_j^2=1$. Angles zero and pi modulo a full turn qualify.

### Can a rotation be asymmetric?

A quarter-turn sends one to i, but the same turn sends i to minus one. The reversed triple need not fit.

## 5. Design choices and computational cost

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Negative weighting | focus on hard examples | easy examples dominate | false negatives dominate |

**Strength.** Composition and inversion have direct geometric meanings.

**Assumptions and limitations.** Coordinate magnitudes cannot change under an exact rotation. Coordinatewise rotations commute.

**Time and space.** A score costs $O(d)$ time and one relation stores d angles. Ranking n tails takes $O(nd)$ time.

## 6. Experiment

Sweep the angle for two targets of different radii. Compare a real block rotation with complex multiplication.

<details>
<summary>Worked solution</summary>

At a quarter-turn the unit target is matched exactly. The radius-two target still has distance one.

</details>

## 7. Problem set

1. Which rotations are their own inverses?
2. Can a rotation be asymmetric?
3. Sweep the angle for two targets of different radii. Compare a real block rotation with complex multiplication.

[Open the problem set](../notebooks/11_rotate.ipynb) · [TransE, TransR and TransH](../notes/10_translations.md) · [ComplEx](../notes/12_complex.md)

Further reading · [RotatE](https://arxiv.org/abs/1902.10197)
