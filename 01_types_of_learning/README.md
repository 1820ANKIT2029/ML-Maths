# Module 01 · Types of Learning

**Syllabus p. 1** · Five ways to learn from delivery data

[Independent problem · One route log, three questions](../exercises/README.md#01-one-route-log-three-questions)

A courier has just left the depot. **Which stop will the driver visit next?** A model can learn to predict that from recorded routes. **Which stop should the driver visit next?** To answer that, we need to know how each choice affects the rest of the route.

Start by asking where the feedback comes from. The same records can support several learning tasks.

## Quick Comparison

| Learning type | What the learner gets | Courier task | How to check it |
|---|---|---|---|
| [Supervised](#1-supervised-learning) | Inputs paired with observed outcomes | Predict delivery time | Mean squared error on new trips |
| [Unsupervised](#2-unsupervised-learning) | Observations and a criterion for finding structure | Group couriers around pickup points | Walking distances and stability of the groups |
| [Reinforcement](#3-reinforcement-learning) | Actions, rewards and subsequent states | Choose whether to continue a route | Return over complete trips |
| [Semi-supervised](#4-semi-supervised-learning) | Some verified labels and many unlabeled examples | Flag delay complaints | Precision and recall on reviewed messages |
| [Self-supervised](#5-self-supervised-learning) | Targets constructed from the data itself | Predict the next stop in a recorded route | Log loss on unseen routes |

These categories can overlap. Self-supervised learning often falls under the broader heading of unsupervised learning because both can use unlabeled data. The defining feature of self-supervision is how it creates a target. A team might pretrain a model by predicting missing words in customer messages, then fine-tune it on complaints labeled by staff. The first stage is self-supervised and the second is supervised.

## 1. Supervised Learning

**How many minutes will this delivery take?** For each completed trip, pair the information available at dispatch $\mathbf x_i$ with the observed duration $y_i$. Subtracting the dispatch time from the arrival time supplies the label automatically.

A model $h$ produces a prediction. A loss $\ell$ scores its error. Training selects a model from a family $\mathcal H$ by minimizing the average loss over $n$ training examples.

$$
\hat h\in\arg\min_{h\in\mathcal H}
\frac{1}{n}\sum_{i=1}^{n}\ell\big(h(\mathbf x_i),y_i\big).
$$

- **Regression** predicts a number. Under squared error, the best possible prediction at a given input is the conditional mean $\mathbb E[Y\mid\mathbf X=\mathbf x]$.
- **Classification** can estimate the probability that a delivery will be late. Under cross-entropy, the true conditional class probabilities minimize expected loss. A fitted model only estimates them.

### Check the baseline

Three trips of $1,2,3$ km take $2,3,7$ minutes. The mean time is $4$ minutes. Predicting that for every trip gives a mean squared error of

$$
\mathrm{MSE}=\frac{(2-4)^2+(3-4)^2+(7-4)^2}{3}
=\frac{14}{3}\approx4.67\ \text{min}^2.
$$

The line $\hat y=-1+2.5x$ predicts $1.5,4,6.5$ minutes and lowers training MSE to $0.5\ \text{min}^2$. [Module 02](../02_core_math_prerequisites/README.md) derives the line. Whether it predicts future trips better is a separate question.

**Evaluate on the right trips.** To forecast future deliveries, split by time. To measure performance on new customers, keep each customer in one split. Fit preprocessing on the training portion of each fold. Compare models on the same validation splits and use the test set once after selecting the model.

## 2. Unsupervised Learning

**Where should two vans wait for four couriers?** The couriers finish at positions $1,3,7,9$ along a road. Nobody has assigned them to vans. We choose to penalize long walks by squaring each distance.

K-means places $K$ centers $\boldsymbol\mu_k$ to minimize the sum of squared distances to the nearest center.

$$
J=\sum_{i=1}^n\min_{1\le k\le K}
\lVert\mathbf x_i-\boldsymbol\mu_k\rVert_2^2.
$$

1. **Assign.** Start the vans at $1$ and $9$. The nearest-center groups are $\{1,3\}$ and $\{7,9\}$. Their total cost is $0^2+2^2+2^2+0^2=8$.
2. **Update.** Move each van to its group mean, $2$ and $8$. Each courier now walks one unit, so the cost falls to $4$.
3. **Repeat.** The assignments stay the same on the next pass. The centers have stopped moving.

**Check the choice of distance.** If you combine kilometres and minutes, changing units can change the groups. Choose scales that reflect the cost of a long walk. Try several starting positions because K-means can settle on a local minimum. [Module 04](../04_unsupervised_learning/notes/01_k_means.md) shows two solutions with different costs.

Other unsupervised tasks use different criteria. Principal component analysis (PCA) can compress route features, while an isolation forest can flag unusual trips for review.

## 3. Reinforcement Learning

**Should the driver stop now or continue to a fork?** A policy $\pi(a\mid s)$ describes how the driver chooses an action $a$ in state $s$. Each action can change both the immediate reward and the choices available later.

The goal is to maximize expected return. With discount $\gamma$, the return from step $t$ is $G_t=R_{t+1}+\gamma R_{t+2}+\gamma^2R_{t+3}+\cdots$. A terminal state ends the sum. For a continuing task with bounded rewards, choosing $0\le\gamma<1$ keeps it finite.

In a Markov decision process, the current state and action determine the distribution of the next reward and state. The best expected return from state $s$ satisfies the Bellman optimality equation

$$
V^\star(s)=\max_a\mathbb E\!\left[
R_{t+1}+\gamma V^\star(S_{t+1})
\mid S_t=s,A_t=a
\right].
$$

For each action, average over its possible rewards and next states. Then choose the action with the highest expected value.

### What does a wrong turn cost?

Stopping pays $1$ credit immediately. Continuing pays $0$ now, followed by $+2$ for the good exit or $-4$ for the wrong exit. Use $\gamma=0.9$.

| Behavior at the fork | Value of continuing | Better first action |
|---|---|---|
| Always takes the good exit | $0.9(2)=1.8$ | Continue |
| Takes the wrong exit 20% of the time | $0.9[0.8(2)+0.2(-4)]=0.72$ | Stop |

The second row evaluates a driver with a fixed error rate. [Module 05](../05_reinforcement_learning/REVISION.md#one-fork-three-decisions) uses this distinction to compare Q-learning and SARSA.

**Evaluate the policy you will use.** A simulator lets the agent explore. Offline learning from logs depends on which actions the recorded drivers took. Check how well the logs cover the proposed actions. In simulation, compare returns across fresh episodes and multiple random seeds, including any randomness the deployed policy will keep.

## 4. Semi-Supervised Learning

**Which messages report a delay?** Staff have reviewed only a fraction of customer messages. We can train a classifier with parameters $\theta$ on both the reviewed examples $\mathcal D_L$ and the unreviewed messages $\mathcal D_U$. One common objective is

$$
\mathcal L(\theta)=
\mathcal L_{\text{labeled}}(\theta;\mathcal D_L)
+\lambda\,\mathcal L_{\text{unlabeled}}(\theta;\mathcal D_U),
\qquad \lambda\ge0.
$$

The weight $\lambda$ controls the influence of unlabeled examples. Setting it to zero gives a supervised baseline.

### Try one round of self-training

Fit a classifier on reviewed training messages. For each unreviewed message, let $p$ be its estimated probability of reporting a delay. Accept the predicted class as a temporary **pseudo-label** only if $\max(p,1-p)\ge0.95$.

| $p$ | Confidence in the predicted class | Training decision |
|---:|---:|---|
| 0.97 | 0.97 | Add as a delay |
| 0.60 | 0.60 | Leave unlabeled |
| 0.03 | 0.97 | Add as a non-delay |

Retrain on the verified examples together with the accepted pseudo-labels. A confident error can reinforce itself, especially if the unreviewed pool contains messages from a new region or language. Other approaches include label spreading between similar examples and consistency training on different views of the same example.

**Check whether unlabeled data helps.** Reserve independently reviewed validation and test messages before building the unlabeled pool. Tune the confidence threshold and $\lambda$ on validation data. Compare precision and recall against the same classifier trained only on verified labels.

## 5. Self-Supervised Learning

**What stop came next in a recorded route?** The route itself supplies the target. For the sequence **Depot → Market → Station**, shifting the sequence by one stop creates two training examples.

| Input visible to the model | Target |
|---|---|
| Depot | Market |
| Depot → Market | Station |

A causal model sees only the preceding stops. For a route of $T$ stops, $p_\theta$ gives the model’s predicted probabilities for the next stop. The average next-stop loss is

$$
\mathcal L=-\frac{1}{T-1}\sum_{t=1}^{T-1}
\log p_\theta(x_{t+1}\mid x_1,\ldots,x_t).
$$

If the model assigns probabilities $0.8$ and $0.5$ to the two observed targets, the average loss is $-(\log 0.8+\log 0.5)/2\approx0.458$. This measures how well it predicts the recorded choices. A faster route might visit the stops in a different order.

[Next-token prediction](../07_nlp/notes/20_causal_lm.md) uses the same shift in language models. Masked models instead reconstruct hidden words or image patches from visible context.

<details>
<summary>How contrastive learning creates targets from pairs</summary>

Create two views of a parcel photo using crops that keep the parcel visible. The views form a positive pair. Compare the first view with its partner and $K-1$ other photos. In the InfoNCE loss, $s^+$ is the similarity of the positive pair and $s_j^-$ are similarities to the other examples. A lower temperature $\tau>0$ puts more weight on the highest similarity.

$$
\mathcal L_{\text{InfoNCE}}=-\log
\frac{\exp(s^+/\tau)}
{\exp(s^+/\tau)+\sum_{j=1}^{K-1}\exp(s_j^-/\tau)}.
$$

A crop that removes the parcel can accidentally teach the model to match backgrounds. Choose transformations that preserve the information the downstream task needs.

</details>

**Test what transferred.** Freeze the pretrained encoder and train a linear classifier on labeled examples. This is a **linear probe**. Compare it with fine-tuning on the same split. Full fine-tuning updates the base weights. Low-rank adaptation (LoRA) typically freezes those weights and trains low-rank matrices that modify the model’s output.

## Choosing a method for a new problem

| Situation | Starting point | What could go wrong? |
|---|---|---|
| You have labeled spam and legitimate emails. | Compare supervised logistic regression with a tree ensemble. | Near-duplicate emails in different splits can inflate performance. |
| You want to find unusual sensor readings without fault labels. | Try an isolation forest and review its highest-scoring anomalies. | A rare operating mode can be perfectly normal. |
| A robot’s next move changes what it can reach. | Try reinforcement learning in simulation. DQN uses discrete actions. SAC can learn continuous controls. | A reward for speed alone can favor collisions or dropped objects. |
| A few factory images have verified defect labels. | Compare semi-supervised self-training or FixMatch against a labeled-only baseline. | A crop might remove the defect while keeping its label. |
| You have hours of speech and few transcripts. | Pretrain on masked audio, then fine-tune for transcription. | Pretraining on a narrow range of speakers can limit transfer. |

## Check your understanding

1. A model predicts the next stop accurately. What evidence would show that following its predictions reduces delivery time?
2. A classifier gives a message a delay probability of $0.04$. Would the self-training rule accept it?
3. A team hides a word in each message, then trains a model to reconstruct it. How does the source of the target differ from a pseudo-label?

<details>
<summary>Check your answers</summary>

1. Compare complete delivery times under the proposed policy and a baseline on comparable routes, for example in a simulator. Agreement with past drivers measures imitation.
2. Yes. The predicted class is non-delay, with confidence $1-0.04=0.96$.
3. The hidden word was recorded in the original message. A pseudo-label comes from a model’s prediction and can be wrong.

</details>

## Further study

- [Stanford CS229 syllabus](https://cs229.stanford.edu/syllabus-autumn2018.html) — Compare the feedback available in linear regression (lecture 2), K-means (lecture 13) and Q-learning (lecture 18).
- [scikit-learn user guide](https://scikit-learn.org/stable/) — Open the semi-supervised learning section to compare self-training with label propagation.
- [Hugging Face Deep RL Course](https://huggingface.co/learn/deep-rl-course/en/unit0/introduction) — Compare the Q-table in Unit 2 with the neural network that estimates action values in Unit 3.
- [How do Transformers work?](https://huggingface.co/learn/llm-course/chapter1/4?fw=pt) — See how a language model gets training targets from raw text before fine-tuning on labeled examples.
