# Module 17 · Revision guide

[All twelve topics and problem sets](README.md)

## Notation

Each lesson labels its own rows and columns. Check whether a row is an example, a time window, a worker or a candidate before multiplying matrices.

| Symbol | Meaning |
|---|---|
| $X\in\mathbb R^{n\times d}$ | n observations by d input features |
| $X_{i:},X_{:j}$ | Row i and column j |
| $X^\top$ | Transpose, exchanging rows and columns |
| $\mathbf1_k,I_k$ | A column of k ones and the identity matrix of order k |
| $\mathbf1[A]$ | Indicator equal to one when A holds and zero otherwise |
| $\operatorname{diag}(v)$ | Matrix with the entries of vector v along its diagonal |
| $\odot,\oslash$ | Elementwise multiplication and division, with nonzero denominators |
| $\ell(y,\hat y)$ | Loss of one prediction against its observed target |
| $\hat R$ | Empirical mean loss on a declared sample |
| $\nabla_w L$ | Gradient of an objective L with respect to the parameter vector w |
| $\lceil x\rceil$ | Smallest integer greater than or equal to x |

### Recognize the operation

- **Sum or average.** A binary membership matrix M selects rows. Multiply by a loss vector e to obtain group totals. Divide by group counts $M\mathbf1$ to obtain rates.
- **Weight.** For losses stored as cases by model in L, the vector $L^\top w$ averages each model over the same case weights w. Normalize the weights to sum to one.
- **Require all conditions.** If E stores verified passes and r identifies required tests, $(\mathbf1-E)r$ counts missing passes. A mandatory failure blocks promotion.
- **Wait for every dependency.** Completion times follow the maximum parent finish time plus the task duration. Summing the times of parallel branches overstates elapsed time.

## Worked release case · Shipment delay alerts

A team predicts whether a shipment will be late using information available at dispatch. A missed delay costs six units and a needless alert costs one. Outcomes become available 48 hours later. Assume for this exercise that the alert records a warning and does not change the shipment outcome.

~~~text
Historical events -> point-in-time features -> matched evaluation
                                                    |
                                           version + evidence
                                                    |
                                             limited rollout
                                             /             \
                                     errors now       labels in 48 h
                                          |                 |
                                   service health      decision costs
                                          +--------+--------+
                                                   |
                                        advance, hold or revert
~~~

### 1. Check the historical boundary

At a cutoff of 12:00, a package scan recorded at 11:45 but delivered to the feature store at 12:05 is unavailable. A training label for a dispatch at time t is eligible at a fit time T only if $t+48\text{ hours}\le T$ under the assumed fixed delay.

A reliable historical dataset must preserve both the original decision time and the availability of its inputs. A date-based split applied to a table assembled using future corrections still leaks information.

### 2. Compare decision policies

For calibrated delay probability p, the expected cost of alerting is $1-p$ and the expected cost of silence is $6p$. The unconstrained break-even probability is $1/7$. If dispatchers can review only a fixed number of shipments, rank eligible cases by expected saving $6p-(1-p)=7p-1$.

Evaluate two locked policies on the same 1,000 mature validation cases. The columns below are false alarms and misses.

$$
\begin{bmatrix}80&40\\140&20\end{bmatrix}
\begin{bmatrix}1\\6\end{bmatrix}
=\begin{bmatrix}320\\260\end{bmatrix}.
$$

The second policy makes 160 mistakes compared with 120 for the first, but saves 60 units. This comparison tells us nothing about queue latency or current approval status. Evaluate those independently.

### 3. Verify the release bundle

Record the snapshot ID, split manifest, transformation version, training configuration, environment, fitted artifact, threshold, validation report and approval. Keep the prior deployment available with its compatible transformations.

Suppose the rows are incumbent and candidate. Columns represent quality, compatibility and approval. Every column is required.

$$
E=\begin{bmatrix}1&1&1\\1&1&0\end{bmatrix},\qquad
(\mathbf1-E)\begin{bmatrix}1\\1\\1\end{bmatrix}
=\begin{bmatrix}0\\1\end{bmatrix}.
$$

The candidate must wait for approval. After the missing evidence is supplied and verified, rerun the applicable checks against that same artifact. An independent final assessment remains separate from development decisions.

### 4. Inspect the canary by version

During a later approved trial, 5 percent of 20,000 requests reach the candidate. Of the 19,000 control requests, 19 fail. Of the 1,000 candidate requests, 15 fail.

| Population | Failures | Error rate |
|---|---:|---:|
| Control | 19 / 19,000 | 0.10% |
| Candidate | 15 / 1,000 | 1.50% |
| Combined | 34 / 20,000 | 0.17% |

Suppose the predeclared operating rule pauses a rollout above 1 percent candidate errors after at least 1,000 candidate requests. Pause this rollout. The overall rate would have hidden the breach. Investigate traces for the new feature lookup and check whether restoring the previous version brings errors down. This example rule is a safety stop, not a statistical test of causality.

### 5. Relate the incident to reliability and capacity

For a 99.9 percent good-event objective, a 0.17 percent failure rate burns the budget at 1.7 times the permitted pace. If the reporting period contains one million requests, its allowance is 1,000 bad events. This window used 34 of them, or 3.4 percent.

Suppose arrivals reach 320 requests per minute and each ready replica supports 100. At an 80 percent utilization target, request $\lceil320/(100\cdot0.8)\rceil=4$ replicas. If only two are ready for two minutes, the queue grows by 240 requests. Four ready replicas then provide 80 spare requests per minute, so clearing the queue takes three more minutes under constant load and no drops.

### 6. Wait for outcomes before concluding model quality changed

After labels mature, calculate cost by route and time period. If remote shipments now represent a larger share, compare both fixed-mix and observed-mix cost. Report missing-label rates separately. If follow-up calls actually prevent delays, change the experiment design to estimate intervention effects.

For a generative support assistant, extend the manifest with prompt, model, retrieval index and tool policy. Replace shipment misses with independently reviewed outcomes such as a supported resolution or a justified abstention. Keep access checks distinct from quality scoring.

## Closed-book checks

1. A worker contributes 40 targets with mean loss 0.3 and another contributes 160 with mean loss 0.1. What is pooled loss?
2. Two parallel tasks take six and nine minutes. They follow a two-minute setup and precede a four-minute validation. How much elapsed time does reducing the six-minute task to three save?
3. A service receives no requests in a measurement window. What good-event fraction should be reported?
4. An assistant spends 120 credits on 2,000 requests and verifies 1,500 resolutions. What are the costs per request and per verified resolution?

<details>
<summary>Worked answers</summary>

1. $(40\cdot0.3+160\cdot0.1)/200=0.14$. Equal worker weights would give 0.2.
2. Zero, assuming sufficient workers. The critical path still takes $2+9+4=15$ minutes.
3. The fraction is unavailable because the denominator is zero. Check whether traffic stopped or telemetry failed.
4. $120/2000=0.06$ credits per request and $120/1500=0.08$ per verified resolution.

</details>
