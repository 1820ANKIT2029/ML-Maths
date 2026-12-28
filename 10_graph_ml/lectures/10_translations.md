# 10.3a · TransE, TransR and TransH

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Note](../notes/10_translations.md) · [Lecture](../lectures/10_translations.md) · [Notebook](../notebooks/10_translations.ipynb)

**Syllabus coverage.** TransE / TransR / TransH

## 1. Can a relation act like a displacement between entities?

A triple such as (city, located in, country) suggests moving from one entity vector toward another. TransE adds a relation vector. TransH and TransR first choose which coordinates matter for the relation, so entities can differ along irrelevant directions.

![TransE, TransR and TransH · The bottom points are in relation space. A good triple has a small residual after translating the projected head toward the projected tail.](../diagrams/10_translations.svg)

## 2. Mathematical formulation and derivation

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

## 3. A worked example

Multiply **Hyperplane projection** by **Entity columns**. Predict the shape of **Projected columns** and compute its top-left entry.

![Hyperplane projection times Entity columns gives Projected columns](../diagrams/matrix/10_translations.svg)

$$
\begin{bmatrix}1&0\\0&0\end{bmatrix}\quad\times\quad\begin{bmatrix}1&3&3\\2&4&-1\end{bmatrix}=\begin{bmatrix}1&3&3\\0&0&0\end{bmatrix}\tag{3}
$$

The first entry is $(1)(1) + (0)(2)=1$. The head is (1,2). The tails (3,4) and (3,-1) differ before projection but coincide afterward. Translation (2,0) fits both exactly in this plane.

### Why does TransE struggle with one-to-many relations?

Assume two tails each have TransE distance at most $\epsilon$ from the same translated point. Add and subtract that point and apply the triangle inequality.

$$
\|t_1-t_2\|\le\|t_1-(h+r)\|+\|h+r-t_2\|\le2\epsilon\tag{4}
$$

As the tolerated error approaches zero the tails are forced together. A projection only requires the projected tails to coincide.

## 4. Why must the TransH normal have unit norm?

Only then does subtracting its dot product times the normal remove the full normal component with this formula.

### Can a TransR map reproduce TransH?

With equal dimensions choose the learned matrix to be the orthogonal projector. A general relation matrix need not be symmetric or idempotent.

## 5. Design choices and computational cost

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Relation width k | TransR capacity | loses distinctions | overfits rare relations |

**Strength.** Relation spaces can ignore irrelevant coordinates.

**Assumptions and limitations.** TransE struggles with multiple distinct exact tails. A zero projection is a degenerate solution without suitable training constraints.

**Time and space.** TransE and TransH score in $O(d)$ time. Dense TransR takes $O(kd)$ work and parameters per relation.

## 6. Experiment

Compare three fixed maps on two valid tails and one distractor. Report distances in each relation space.

<details>
<summary>Worked solution</summary>

The hyperplane ignores the second coordinate. The distractor must still have positive projected distance.

</details>

## 7. Problem set

1. Why must the TransH normal have unit norm?
2. Can a TransR map reproduce TransH?
3. Compare three fixed maps on two valid tails and one distractor. Report distances in each relation space.

[Open the problem set](../notebooks/10_translations.ipynb) · [RotatE](../notes/11_rotate.md) · [DistMult](../notes/13_distmult.md) · [OpenKE and PyKEEN · Reproducible Link Prediction](../notes/17_kge_toolkits.md)

Further reading · [TransR](https://nlp.csai.tsinghua.edu.cn/~lyk/publications/aaai2015_transr.pdf)
