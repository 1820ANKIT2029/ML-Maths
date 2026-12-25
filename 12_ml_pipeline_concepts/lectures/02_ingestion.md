# 12.2 · Data Collection and Ingestion

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Note](../notes/02_ingestion.md) · [Lecture](../lectures/02_ingestion.md) · [Notebook](../notebooks/02_ingestion.ipynb)

**Syllabus coverage.** Data collection and ingestion

## 1. Can a correct-looking join change the population being modeled?

Suppose one shipment has four scans and another has one. Joining raw scans to shipment labels gives the first shipment four votes. Decide the unit of analysis and preserve it through collection, replay and enrichment.

![Data Collection and Ingestion · Group eligible events by order before attaching them. Verify both the number of orders and the number of unmatched keys.](../diagrams/02_ingestion.svg)

## 2. Mathematical formulation and derivation

| Symbol | Meaning and shape |
|---|---|
| $Z$ | m by d event feature matrix |
| $G$ | n orders by m event membership |
| $D$ | diagonal matrix of counts |
| $t_j,u_j$ | event and arrival times |
| $c_i$ | prediction cutoff for order i |

$$
G_{ij}=\mathbf1[\mathrm{key}_j=i,\ t_j\le c_i,\ u_j\le c_i],\quad D=\operatorname{diag}(G\mathbf1),\quad X=D^{-1}GZ\tag{1}
$$

Each row selects only available events. Dividing totals by counts gives means for nonempty rows. Retain unmatched orders with an explicit missing-value rule. With count $d_i$ and order loss $\ell_i$ a repeated-label join changes the objective to

$$
\hat R_{\rm joined}=\frac{\sum_i d_i\ell_i}{\sum_i d_i}\tag{2}
$$

The equality assumes repeated copies incur the same loss. A zero count removes the order in an inner join. Compare key coverage before and after the join and store the extraction version so the dataset can be reconstructed.

## 3. A worked example

Multiply **Membership** by **Event amounts**. Predict the shape of **Order totals** and compute its top-left entry.

![Membership times Event amounts gives Order totals](../diagrams/matrix/02_ingestion.svg)

$$
\begin{bmatrix}1&1&0\\0&0&1\end{bmatrix}\quad\times\quad\begin{bmatrix}2\\6\\9\end{bmatrix}=\begin{bmatrix}8\\9\end{bmatrix}\tag{3}
$$

The first entry is $(1)(2) + (1)(6) + (0)(9)=8$. The sums are eight and nine. Counts two and one convert them to means four and nine.

### How large is duplication bias?

For order losses zero and one with counts four and one compare the two estimators.

$$
\hat R_{\rm orders}=(0+1)/2=0.5,\quad \hat R_{\rm joined}=(4\cdot0+1)/5=0.2\tag{4}
$$

The model is unchanged. Only the implicit sampling weights changed.

## 4. Why keep arrival time?

A corrected event can be dated yesterday but enter the database tomorrow. It was unavailable at today's decision.

### When does replay preserve totals?

An idempotent import recognizes a repeated event key and applies a fixed rule to genuine revisions.

## 5. Design choices and computational cost

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Lookback | eligible history | sparse signal | stale context |

**Strength.** Explicit lineage makes replay auditable.

**Assumptions and limitations.** Arrival delays and survivor selection can change inclusion rates.

**Time and space.** A keyed streaming sum for m events costs expected $O(md)$ work and $O(nd)$ state.

| Method or check | How to use it |
|---|---|
| **Sampling** | Document which orders could enter the source. |
| **Batch** | Snapshot the extraction and its cutoff. |
| **Stream** | Handle delayed events and repeated deliveries. |
| **Join** | Check key cardinality and unmatched records. |

## 6. Experiment

Replay an event batch twice, remove duplicate IDs and enforce both date cutoffs before aggregating.

<details>
<summary>Worked solution</summary>

The late event is absent and repeated delivery does not double the totals.

</details>

## 7. Problem set

1. Why keep arrival time?
2. When does replay preserve totals?
3. Replay an event batch twice, remove duplicate IDs and enforce both date cutoffs before aggregating.

[Open the problem set](../notebooks/02_ingestion.ipynb) · [Data Validation · Great Expectations and TFX](../notes/03_data_validation.md) · [Aggregation and Group Features](../notes/20_group_features.md) · [Data Leakage Prevention](../notes/29_leakage.md)

Further reading · [Pandas](https://pandas.pydata.org/docs/user_guide/merging.html) · [Rules](https://developers.google.com/machine-learning/guides/rules-of-ml)
