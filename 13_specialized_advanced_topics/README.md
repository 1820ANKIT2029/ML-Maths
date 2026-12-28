# Module 13: Specialized & Advanced Topics

**PDF reference** pp. 24–25 · **13 topics** · [Revision guide and notation](REVISION.md)

[Independent problem · When transfer hurts](../exercises/README.md#13-when-transfer-hurts) · [Create a blank notebook](../tools/PRACTICE.md) · [Proof audit](../audit/13.md)

What changes when labels are scarce, tasks arrive one at a time, or different participants hold the data? Each lesson starts with one of these constraints and derives a learning rule from it. The notes and problem sets follow the teaching approach of [Stanford CS229](https://github.com/maxim5/cs229-2018-autumn).

## How to study

1. **Note** — Trace the diagram, read the symbol table and calculate the first entry of the matrix product by hand.
2. **Lecture** — Follow the derivation and answer the review questions before expanding the solutions.
3. **Notebook** — Open the individual file in Google Colab and choose a Python CPU runtime. Predict the outcome, check the small matrix example, then change one assumption. The notebooks use local synthetic examples, NumPy, Matplotlib and, in the active learning lab, scikit-learn. Each starts independently with no saved outputs.

## Suggested routes

- **Reusing knowledge** — Transfer learning → domain adaptation → multi-task learning. Track which features, weights and tasks are shared.
- **Scarce labels** — Meta-learning → few-shot → one-shot → zero-shot. Count labels per new class and identify what information replaces missing labels.
- **Learning over time** — Active learning → online learning → continual learning → curriculum learning. Ask who chooses the next example and when its label becomes available.
- **Multiple participants** — Federated learning → self-play. Compare a shared training objective with opposing objectives.

The experiments isolate one mechanism at a time. For example, the transfer lesson trains a small linear representation, federated learning simulates local clients and self-play uses a two-action game. No external data, pretrained weights or distributed infrastructure are required.

## Further study

- [Learn PyTorch for Deep Learning](https://www.learnpytorch.io/) — In Lesson 06, check which pretrained weights stay fixed and which parameters change during transfer learning.
- [Natural Language Processing with Transformers](https://github.com/nlp-with-transformers/notebooks) — Try the Chapter 9 notebook on learning with few or no labels alongside the few-shot and zero-shot lessons.

## Syllabus Checklist

### 1. Learning paradigms

- [x] a. Transfer Learning · [Note](notes/01_transfer_learning.md) · [Lecture](lectures/01_transfer_learning.md) · [Notebook](notebooks/01_transfer_learning.ipynb)
- [x] b. Domain Adaptation · [Note](notes/02_domain_adaptation.md) · [Lecture](lectures/02_domain_adaptation.md) · [Notebook](notebooks/02_domain_adaptation.ipynb)
- [x] c. Multi-task Learning · [Note](notes/03_multitask_learning.md) · [Lecture](lectures/03_multitask_learning.md) · [Notebook](notebooks/03_multitask_learning.ipynb)
- [x] d. Meta-Learning (MAML, Prototypical Networks) · [Note](notes/04_meta_learning.md) · [Lecture](lectures/04_meta_learning.md) · [Notebook](notebooks/04_meta_learning.ipynb)
- [x] e. Few-Shot Learning · [Note](notes/05_few_shot.md) · [Lecture](lectures/05_few_shot.md) · [Notebook](notebooks/05_few_shot.ipynb)
- [x] f. Zero-Shot Learning · [Note](notes/06_zero_shot.md) · [Lecture](lectures/06_zero_shot.md) · [Notebook](notebooks/06_zero_shot.ipynb)
- [x] g. One-Shot Learning · [Note](notes/07_one_shot.md) · [Lecture](lectures/07_one_shot.md) · [Notebook](notebooks/07_one_shot.ipynb)
- [x] h. Active Learning · [Note](notes/08_active_learning.md) · [Lecture](lectures/08_active_learning.md) · [Notebook](notebooks/08_active_learning.ipynb)
- [x] i. Online Learning · [Note](notes/09_online_learning.md) · [Lecture](lectures/09_online_learning.md) · [Notebook](notebooks/09_online_learning.ipynb)
- [x] j. Continual Learning · [Note](notes/10_continual_learning.md) · [Lecture](lectures/10_continual_learning.md) · [Notebook](notebooks/10_continual_learning.ipynb)
- [x] k. Curriculum Learning · [Note](notes/11_curriculum_learning.md) · [Lecture](lectures/11_curriculum_learning.md) · [Notebook](notebooks/11_curriculum_learning.ipynb)
- [x] l. Federated Learning · [Note](notes/12_federated_learning.md) · [Lecture](lectures/12_federated_learning.md) · [Notebook](notebooks/12_federated_learning.ipynb)
- [x] m. Self-play · [Note](notes/13_self_play.md) · [Lecture](lectures/13_self_play.md) · [Notebook](notebooks/13_self_play.ipynb)
