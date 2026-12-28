# 10.3a · TransE, TransR and TransH

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Note](../notes/10_translations.md) · [Lecture](../lectures/10_translations.md) · [Notebook](../notebooks/10_translations.ipynb)

### 1. The Big Picture (What & Why)

**Can a relation act like a displacement between entities?**

A triple such as (city, located in, country) suggests moving from one entity vector toward another. TransE adds a relation vector. TransH and TransR first choose which coordinates matter for the relation, so entities can differ along irrelevant directions.

### 2. How It Works (Intuition & Algorithm)

~~~text
Choose a relation-specific projection
      |
      v
Translate the head and compare with the tail
      |
      v
Rank correct triples ahead of corruptions
~~~

### 3. Visual / Diagram

![TransE, TransR and TransH · The bottom points are in relation space. A good triple has a small residual after translating the projected head toward the projected tail.](../diagrams/10_translations.svg)

The bottom points are in relation space. A good triple has a small residual after translating the projected head toward the projected tail.

### 4. The Math (Normal Form & Core Equations)

| Symbol | Meaning and shape |
|---|---|
| $h,t$ | head and tail columns in d dimensions |
| $r$ | translation of dimension k |
| $P_r$ | k by d projection |
| $w_r$ | unit normal for TransH |
| $D$ | triple distance |
| $\gamma$ | positive ranking margin |

$$
D(h,r,t)=\|P_rh+r-P_rt\|_2,\quad P_r=\begin{cases}I&\text{TransE}\\I-w_rw_r^\top&\text{TransH}\\M_r&\text{TransR}\end{cases}\tag{1}
$$

TransE and TransH use $k=d$. For TransH, $P_rw_r=0$ and $P_r^2=P_r$ follow from $w_r^\top w_r=1$. To translate within the hyperplane take $w_r^\top r=0$. TransR learns a full map $M_r$ into relation space. Lower distance means a better match. Construct a negative triple by replacing the head or tail and checking training positives.

$$
L=\sum_{(a,b)}[\gamma+D(a)-D(b)]_+,\qquad \nabla_hD=P_r^\top e/\|e\|_2,\quad e=P_r(h-t)+r\tag{2}
$$

Here a is positive, b is corrupted and the bracket clips below zero. For $e\ne0$, differentiating $D^2=e^\top e$ at fixed relation gives $2D\,dD=2e^\top P_r(dh-dt)$. This yields the displayed gradient and its negative for the tail. At $e=0$, zero is a valid subgradient of the norm. On an active pair subtract the negative triple's distance gradient from the positive triple's, combining all contributions to shared parameters. Apply norm constraints and keep TransH normals normalized. If ranking by similarity, negate D.

#### Worked example

Multiply **Hyperplane projection** by **Entity columns**. Predict the shape of **Projected columns** and compute its top-left entry.

![Hyperplane projection times Entity columns gives Projected columns](../diagrams/matrix/10_translations.svg)

$$
\begin{bmatrix}1&0\\0&0\end{bmatrix}\quad\times\quad\begin{bmatrix}1&3&3\\2&4&-1\end{bmatrix}=\begin{bmatrix}1&3&3\\0&0&0\end{bmatrix}\tag{3}
$$

The first entry is $(1)(1) + (0)(2)=1$. The head is (1,2). The tails (3,4) and (3,-1) differ before projection but coincide afterward. Translation (2,0) fits both exactly in this plane.

### 5. Key Hyperparameters & Trade-offs

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Relation width k | TransR capacity | loses distinctions | overfits rare relations |

**Strength.** Relation spaces can ignore irrelevant coordinates.

**Assumptions and limitations.** TransE struggles with multiple distinct exact tails. A zero projection is a degenerate solution without suitable training constraints.

**Time and space.** TransE and TransH score in $O(d)$ time. Dense TransR takes $O(kd)$ work and parameters per relation.

### 6. Practical Checks & Companion Notebook

**Experiment.** Compare three fixed maps on two valid tails and one distractor. Report distances in each relation space.

**Sanity check.** The hyperplane ignores the second coordinate. The distractor must still have positive projected distance.

[Open the problem set](../notebooks/10_translations.ipynb)

### 7. Interview / Exam One-Liners & Connections

**Why must the TransH normal have unit norm?**

<details>
<summary>Worked solution</summary>

Only then does subtracting its dot product times the normal remove the full normal component with this formula.

</details>

**Related topics.** [RotatE](../notes/11_rotate.md) · [DistMult](../notes/13_distmult.md) · [OpenKE and PyKEEN · Reproducible Link Prediction](../notes/17_kge_toolkits.md)

Further reading · [TransR](https://nlp.csai.tsinghua.edu.cn/~lyk/publications/aaai2015_transr.pdf)
