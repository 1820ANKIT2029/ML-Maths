# 09.3f · N-HiTS

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Study note](../notes/22_nhits.md) · [Lecture](../lectures/22_nhits.md) · [Notebook](../notebooks/22_nhits.ipynb)

### 1. The Big Picture (What & Why)

**How can a network forecast a long horizon with fewer output coefficients?**

N-HiTS uses pooled histories and forecast contributions at multiple resolutions. A block predicts a small number of knots. Interpolation fills the horizon while later blocks can address finer detail.

### 2. How It Works (Intuition & Algorithm)

~~~text
Pool history at one resolution
     |
     v
Predict forecast knots and backcast
     |
     v
Interpolate and sum across blocks
~~~

### 3. Visual / Diagram

![N-HiTS · Coarse contribution and Total after correction](../diagrams/22_nhits.svg)

The coarse block draws a straight line. Adding signed corrections captures local changes.

### 4. The Math (Normal Form & Core Equations)

| Symbol | Meaning and shape |
|---|---|
| $P_l$ | pooling operation |
| $r_l$ | history residual |
| $k_l$ | knot count |
| $U_l$ | H by k interpolation map |
| $b_l$ | predicted knot values |
| $H$ | forecast length |

$$
(a_l,b_l)=f_l(P_l r_l),\quad r_{l+1}=r_l-a_l,\qquad \hat y=\sum_l U_l b_l\tag{1}
$$

The network $f_l$ produces backcast $a_l$ and coefficients $b_l$. In linear interpolation the weights of two adjacent knots are $1-u$ and $u$, where $u$ is the fractional distance from the left knot. Pairing changes in predicted values with loss gradients yields

$$
(U_l b_l)_j=(1-u)b_{l,i}+ub_{l,i+1},\qquad \nabla_{b_l}L=U_l^\top\nabla_{\hat y}L\tag{2}
$$

Holding other block outputs fixed gives $d\hat y=U_l\,db_l$. Thus $dL=(\nabla_{\hat y}L)^\top U_l\,db_l$, giving the transpose above. Each knot collects errors from all points it influences. Coarse pooling can suppress short spikes, so validate errors at both short and long horizons.

#### Worked example

Multiply **Interpolation** by **Knot values**. Predict the dimensions of **Forecast** and compute its top-left entry.

![Interpolation times Knot values gives Forecast](../diagrams/matrix/22_nhits.svg)

$$
\begin{bmatrix}1&0\\1/2&1/2\\0&1\end{bmatrix}\quad\times\quad\begin{bmatrix}2\\6\end{bmatrix}=\begin{bmatrix}2\\4\\6\end{bmatrix}\tag{3}
$$

The first entry is $(1)(2) + (0)(6)=2$. The center is four. Row sums of one guarantee that constant knots yield a constant output.

### 5. Key Hyperparameters & Trade-offs

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Knot count | forecast resolution | peaks flattened | less parameter saving |

**Strength.** Long smooth horizons need few coefficients.

**Assumptions and limitations.** Abrupt changes between knots need finer blocks. Historical pooling can hide recent extremes.

**Time and space.** Piecewise linear interpolation takes $O(H)$ work and $O(H)$ output space per block without storing a dense matrix.

### 6. Practical Checks & Companion Notebook

**Experiment.** Interpolate a path with progressively more knots and measure the missed peak.

**Sanity check.** A path with a narrow spike needs a knot near that location. Resolution matters as much as the number of knots.

[Open the problem set](../notebooks/22_nhits.ipynb)

### 7. Interview / Exam One-Liners & Connections

**Can linear interpolation overshoot its adjacent knots?**

<details>
<summary>Worked solution</summary>

No. Both weights are nonnegative and add to one. A sum of several blocks has different bounds.

</details>

**Related topics.** [N-BEATS](../notes/21_nbeats.md) · [TimesNet](../notes/24_timesnet.md)

Further reading · [N-HiTS](https://arxiv.org/abs/2201.12886)
