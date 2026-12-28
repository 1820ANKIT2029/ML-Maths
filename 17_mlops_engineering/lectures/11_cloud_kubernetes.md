# 17.11 · Cloud and Kubernetes

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Note](../notes/11_cloud_kubernetes.md) · [Lecture](../lectures/11_cloud_kubernetes.md) · [Notebook](../notebooks/11_cloud_kubernetes.ipynb)

## 1. Why can a service remain overloaded after its autoscaler requests more replicas?

Cloud deployment separates the desired number of model replicas from the number that are scheduled, initialized and ready to serve. A scaling decision changes a target. Resource placement, model loading and health checks determine when capacity actually arrives.

1. Package a versioned predictor and declare per-pod resource requests.
2. Check placement against available resources and set a target replica count.
3. Track readiness, backlog and latency during load changes and rollouts.

~~~text
traffic -> Service -> ready pods
                 ^        |
     readiness checks     +--> metrics --> desired replicas
                 |                             |
                 +--- startup <--- scheduling -+
~~~

![The controller requests four replicas at step one. Two additional replicas become ready only at step three.](../diagrams/11_cloud_kubernetes.svg)

## 2. Mathematical formulation and derivation

| Symbol | Meaning and shape |
|---|---|
| $R$ | resource types by pod types matrix of per-pod requests |
| $x$ | pod-count vector for one node |
| $c$ | available CPU and memory after reservations |
| $n$ | current replica count |
| $u,u^*$ | observed and target metric levels |
| $L_t$ | pending requests at the start of interval t |

For one node each row of R uses its own units. Multiply by the counts and compare each resource total with its own capacity. For a positive scaling target, a simplified proportional controller recommends

$$
Rx\le c,\qquad n_{\rm desired}=\left\lceil n\,u/u^*\right\rceil\tag{1}
$$

Assume metric load per replica falls inversely with the replica count. The actual controller also considers bounds, tolerance, missing metrics and stabilization. If $a_t$ requests arrive and $r_t$ ready replicas can each handle $\mu$ requests per interval, backlog follows

$$
L_{t+1}=\max(0,L_t+a_t-\mu r_t)\tag{2}
$$

Use the ready count for service capacity. This idealization assumes queued work is retained, arrivals can be served during the interval and no work is dropped. It does not reproduce the full Kubernetes control loop.

## 3. A worked example

Multiply **Requests per pod** by **Pod counts**. What shape should **CPU and memory** have? Calculate its first entry before continuing.

![Requests per pod times Pod counts gives CPU and memory](../diagrams/matrix/11_cloud_kubernetes.svg)

$$
\begin{bmatrix}2&1\\4&3\end{bmatrix}\quad\times\quad\begin{bmatrix}2\\1\end{bmatrix}=\begin{bmatrix}5\\11\end{bmatrix}\tag{3}
$$

The first entry is $(2)(2) + (1)(1)=5$. Two model pods and one utility pod request five CPU cores and eleven GiB. A node with six available cores and ten GiB cannot accept this placement despite having a spare core.

#### Why can aggregate capacity be misleading?

For one identical pod type with positive resource requests $r_j$, the maximum count fitting one otherwise empty node is limited by the tightest dimension.

$$
k_{\max}=\min_j\left\lfloor c_j/r_j\right\rfloor\tag{4}
$$

Two nodes each with three GiB free cannot place a single four-GiB pod, even though their combined free memory is six GiB.

## 4. Extending the model

### How much capacity is needed to drain a queue?

Suppose demand stabilizes at a requests per interval and ready replicas offer steady combined service rate $r\mu$. For a starting queue of L requests, solve for the first interval with no remaining backlog.

$$
t_{\rm drain}=\left\lceil L/(r\mu-a)\right\rceil,\qquad r\mu>a\tag{5}
$$

Matching current arrivals only prevents further growth. Clearing earlier backlog requires spare capacity. This helps explain why an instantaneous utilization target can leave long waits after a burst.

### Recover the two ceilings

Under the inverse-load approximation, moving from $n>0$ replicas at utilization $u$ to $k>0$ gives $nu/k$. Requiring $nu/k\le u^*$ gives $k\ge nu/u^*$, so round up and apply any minimum replica floor. This calculation alone does not describe startup delays.

With constant surplus $s=r\mu-a>0$, induction in the backlog recurrence gives $L_t=\max(0,L_0-ts)$. The first nonnegative integer $t$ with $ts\ge L_0$ is $\lceil L_0/s\rceil$. With no surplus and positive backlog the queue cannot drain under this model.

## 5. Design choices and computational cost

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Minimum replicas | warm capacity | cold starts | idle cost |
| Scaling target | desired load per replica | excess capacity | little room for bursts |
| Readiness period | probe frequency | extra probe traffic | slow admission |

**Strengths**

- Rescheduling can replace failed replicas.
- Capacity and readiness are observable separately.

**Limitations**

- Model startup can outlast a burst.
- A poor scaling metric can trigger oscillation.

**Time and space.** Checking a proposed placement for d resources and k pod types costs $O(dk)$ work. A backlog trace over T intervals takes $O(T)$ work and constant streaming state. Network and inference costs depend on the deployed model.

| Concept | How it works and what to check |
|---|---|
| **1. Container image** | Package the inference runtime and pin compatible model dependencies. |
| **2. Pod** | Group containers that share a deployment unit and local resources. |
| **3. Deployment** | Describe a replicated workload and manage replacement of old pods. |
| **4. Service** | Provide a stable network endpoint for eligible backends. |
| **5. Ingress or gateway** | Route external traffic through a controlled entry point. |
| **6. Resource requests** | Reserve schedulable CPU and memory capacity for a pod. |
| **7. Resource limits** | Bound usage and understand CPU throttling and memory termination behavior. |
| **8. Node placement** | Check per-node fit, placement constraints and compatible accelerator availability. |
| **9. Startup probe** | Allow initialization to finish before ordinary health checks take over. |
| **10. Readiness probe** | Keep a loading or temporarily unavailable model out of normal service traffic. |
| **11. Liveness probe** | Restart a stuck process when restart is an appropriate remedy. |
| **12. Horizontal Pod Autoscaler** | Adjust target replica count from resource or custom metrics. |
| **13. Node autoscaling** | Add infrastructure when pending pods need additional suitable capacity. |
| **14. Configuration and identity** | Separate runtime configuration from credentials and use scoped workload identities. |
| **15. Rolling updates** | Account for surge capacity and permitted unavailability while replacing replicas. |

## 6. Engineering case and experiment

A predictor needs two CPU cores and four GiB per replica. A utility process also consumes node resources. The first exercise checks placement. A separate demand simulation assumes enough nodes are available and isolates two intervals of startup delay. Neither experiment contacts a cloud service.

**Lab.** Enumerate feasible placements on one node, then simulate an arrival spike with immediate and delayed readiness.

**Check.** Confirm that every feasible placement satisfies both resources. Delayed capacity must not serve work before the corresponding ready interval.

## 7. Problems for review

**1. What does a ratio of 1.5 recommend for three replicas?**

<details>
<summary>Worked solution</summary>

Five before clamps or stabilization.

</details>

**2. Why might a new pod stay pending?**

<details>
<summary>Worked solution</summary>

No single compatible node can satisfy all of its resource requests and constraints.

</details>

**3. Should readiness require performing an expensive full inference each second?**

<details>
<summary>Worked solution</summary>

Choose a lightweight check that still captures whether the model is able to serve.

</details>

[Open the problem set](../notebooks/11_cloud_kubernetes.ipynb) · [Training Infrastructure](../notes/05_training_infrastructure.md) · [Model Deployment and Serving](../notes/07_deployment_serving.md) · [Model Reliability and SRE](../notes/10_reliability_sre.md)

Further reading · [Kubernetes autoscaling](https://kubernetes.io/docs/tasks/run-application/horizontal-pod-autoscale/) · [Resource management](https://kubernetes.io/docs/concepts/configuration/manage-resources-containers/) · [Pod probes](https://kubernetes.io/docs/concepts/configuration/liveness-readiness-startup-probes/)
