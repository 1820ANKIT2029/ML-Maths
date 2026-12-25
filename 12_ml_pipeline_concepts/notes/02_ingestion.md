# 12.2 · Data Collection and Ingestion

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Note](../notes/02_ingestion.md) · [Lecture](../lectures/02_ingestion.md) · [Notebook](../notebooks/02_ingestion.ipynb)

### 1. The Big Picture (What & Why)

**Can a correct-looking join change the population being modeled?**

Suppose one shipment has four scans and another has one. Joining raw scans to shipment labels gives the first shipment four votes. Decide the unit of analysis and preserve it through collection, replay and enrichment.

### 2. How It Works (Intuition & Algorithm)

~~~text
Record identifiers and event and arrival times
      |
      v
Deduplicate events and restrict them to the cutoff
      |
      v
Aggregate before joining and reconcile row counts
~~~

| Method or check | How to use it |
|---|---|
| **Sampling** | Document which orders could enter the source. |
| **Batch** | Snapshot the extraction and its cutoff. |
| **Stream** | Handle delayed events and repeated deliveries. |
| **Join** | Check key cardinality and unmatched records. |

### 3. Visual / Diagram

![Data Collection and Ingestion · Group eligible events by order before attaching them. Verify both the number of orders and the number of unmatched keys.](../diagrams/02_ingestion.svg)

Group eligible events by order before attaching them. Verify both the number of orders and the number of unmatched keys.

### 4. The Math (Normal Form & Core Equations)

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

#### Worked example

Multiply **Membership** by **Event amounts**. Predict the shape of **Order totals** and compute its top-left entry.

![Membership times Event amounts gives Order totals](../diagrams/matrix/02_ingestion.svg)

$$
\begin{bmatrix}1&1&0\\0&0&1\end{bmatrix}\quad\times\quad\begin{bmatrix}2\\6\\9\end{bmatrix}=\begin{bmatrix}8\\9\end{bmatrix}\tag{3}
$$

The first entry is $(1)(2) + (1)(6) + (0)(9)=8$. The sums are eight and nine. Counts two and one convert them to means four and nine.

### 5. Key Hyperparameters & Trade-offs

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Lookback | eligible history | sparse signal | stale context |

**Strength.** Explicit lineage makes replay auditable.

**Assumptions and limitations.** Arrival delays and survivor selection can change inclusion rates.

**Time and space.** A keyed streaming sum for m events costs expected $O(md)$ work and $O(nd)$ state.

### 6. Practical Checks & Companion Notebook

**Experiment.** Replay an event batch twice, remove duplicate IDs and enforce both date cutoffs before aggregating.

**Sanity check.** The late event is absent and repeated delivery does not double the totals.

[Open the problem set](../notebooks/02_ingestion.ipynb)

### 7. Interview / Exam One-Liners & Connections

**Why keep arrival time?**

<details>
<summary>Worked solution</summary>

A corrected event can be dated yesterday but enter the database tomorrow. It was unavailable at today's decision.

</details>

**Related topics.** [Data Validation · Great Expectations and TFX](../notes/03_data_validation.md) · [Aggregation and Group Features](../notes/20_group_features.md) · [Data Leakage Prevention](../notes/29_leakage.md)

Further reading · [Pandas](https://pandas.pydata.org/docs/user_guide/merging.html) · [Rules](https://developers.google.com/machine-learning/guides/rules-of-ml)
