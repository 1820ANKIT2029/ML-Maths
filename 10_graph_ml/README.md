# Module 10: Graph Machine Learning

**PDF pp. 11–12** · 28 topics · 5 units · [Revision guide and notation](REVISION.md)

[Independent problem · Hidden edges in a walk](../exercises/README.md#10-hidden-edges-in-a-walk) · [Create a blank notebook](../tools/PRACTICE.md) · [Proof audit](../audit/10.md)

Start with a question about a graph. Are you predicting something about a vertex, a pair of vertices or the whole network? Which edges are you allowed to see? The answers determine the matrix you build, the loss you minimize and the way you test the result.

## How to study

1. **Read the note.** Follow the graph diagram. Use the symbol table to identify the dimensions and compute the highlighted matrix entry by hand.
2. **Work through the lecture.** Reproduce the derivation and try the second calculation before reading its interpretation. Each lesson links to research papers or project documentation.
3. **Try the notebook.** Upload one notebook to Google Colab and choose a Python CPU runtime. Each problem set supplies its own small examples, numerical checks and a heatmap. The notebooks use NumPy, Matplotlib and occasionally SciPy. No external data, checkpoints or graph packages are required.

The lessons are original, inspired by the [CS229 lecture and problem-set format](https://github.com/maxim5/cs229-2018-autumn). The larger models are studied through focused numerical experiments. For instance, the KG-BERT lab trains a classifier on synthetic span features and the NeuroLKH lab checks the cost transformation on four cities. The notebooks are saved unexecuted.

## Suggested paths

- **First graph** · [One graph, three calculations](REVISION.md#one-graph-three-calculations) → [DeepWalk](notes/01_deepwalk.md) → [GNN families](notes/07_gnn_families.md) → [Prediction tasks](notes/08_graph_tasks.md)
- **Unseen nodes** · [Inductive evaluation](notes/09_inductive_transductive.md) → [GraphSAGE](../06_deep_learning/notes/48_graphsage.md) → [Relational messages](notes/14_rgcn.md)
- **Knowledge graphs** · [DistMult](notes/13_distmult.md) → [ComplEx](notes/12_complex.md) → [RotatE](notes/11_rotate.md) → [Filtered ranking](notes/17_kge_toolkits.md)
- **Generation** · [GraphRNN](notes/18_graphrnn.md) → [GRAN](notes/19_gran.md) → [Continuous diffusion](notes/22_gdss.md) → [Discrete diffusion](notes/23_digress.md)
- **Optimization** · [Pointers](notes/24_pointer_networks.md) → [Routing constraints](notes/25_attention_vrp.md) → [POMO](notes/26_pomo.md) → [NeuroLKH](notes/27_neurolkh.md)

**Syllabus wording.** Entry 1f lists “OPE” without an expansion. The [proximity lecture](lectures/06_proximity_verse.md) retains this label and treats HOPE and AROPE as possible higher-order proximity topics alongside VERSE. Its reading list links to all three papers.

## Further study

- [UC San Diego CSE 151B](https://sites.google.com/view/cse151b) — Use the two Week 9 GNN slide decks to trace how a node combines information from its neighbors.
- [Stanford CS227](https://web.stanford.edu/class/cs227/) — Read Lecture 6 on ontologies to identify the entity types and relations in a knowledge graph before learning their embeddings.

## Syllabus Checklist

### 1. Graph Representation Learning

- [x] a. DeepWalk · [Note](notes/01_deepwalk.md) · [Lecture](lectures/01_deepwalk.md) · [Notebook](notebooks/01_deepwalk.ipynb)
- [x] b. Node2Vec · [Note](notes/02_node2vec.md) · [Lecture](lectures/02_node2vec.md) · [Notebook](notebooks/02_node2vec.ipynb)
- [x] c. LINE · [Note](notes/03_line.md) · [Lecture](lectures/03_line.md) · [Notebook](notebooks/03_line.ipynb)
- [x] d. SDNE · [Note](notes/04_sdne.md) · [Lecture](lectures/04_sdne.md) · [Notebook](notebooks/04_sdne.ipynb)
- [x] e. Metapath2Vec · [Note](notes/05_metapath2vec.md) · [Lecture](lectures/05_metapath2vec.md) · [Notebook](notebooks/05_metapath2vec.ipynb)
- [x] f. OPE, VERSE · [Note](notes/06_proximity_verse.md) · [Lecture](lectures/06_proximity_verse.md) · [Notebook](notebooks/06_proximity_verse.ipynb)

### 2. Graph Neural Networks

- [x] a. Full GNN listing (see Module 06) · [Note](notes/07_gnn_families.md) · [Lecture](lectures/07_gnn_families.md) · [Notebook](notebooks/07_gnn_families.ipynb)
- [x] b. Node / Link / Graph tasks · [Note](notes/08_graph_tasks.md) · [Lecture](lectures/08_graph_tasks.md) · [Notebook](notebooks/08_graph_tasks.ipynb)
- [x] c. Inductive vs Transductive GNNs · [Note](notes/09_inductive_transductive.md) · [Lecture](lectures/09_inductive_transductive.md) · [Notebook](notebooks/09_inductive_transductive.ipynb)

### 3. Knowledge Graphs

- [x] a. TransE / TransR / TransH · [Note](notes/10_translations.md) · [Lecture](lectures/10_translations.md) · [Notebook](notebooks/10_translations.ipynb)
- [x] b. RotatE · [Note](notes/11_rotate.md) · [Lecture](lectures/11_rotate.md) · [Notebook](notebooks/11_rotate.ipynb)
- [x] c. ComplEx · [Note](notes/12_complex.md) · [Lecture](lectures/12_complex.md) · [Notebook](notebooks/12_complex.ipynb)
- [x] d. DistMult · [Note](notes/13_distmult.md) · [Lecture](lectures/13_distmult.md) · [Notebook](notebooks/13_distmult.ipynb)
- [x] e. R-GCN · [Note](notes/14_rgcn.md) · [Lecture](lectures/14_rgcn.md) · [Notebook](notebooks/14_rgcn.ipynb)
- [x] f. KGBERT · [Note](notes/15_kgbert.md) · [Lecture](lectures/15_kgbert.md) · [Notebook](notebooks/15_kgbert.ipynb)
- [x] g. KGE for QA · [Note](notes/16_kge_qa.md) · [Lecture](lectures/16_kge_qa.md) · [Notebook](notebooks/16_kge_qa.ipynb)
- [x] h. OpenKE, PyKEEN · [Note](notes/17_kge_toolkits.md) · [Lecture](lectures/17_kge_toolkits.md) · [Notebook](notebooks/17_kge_toolkits.ipynb)

### 4. Graph Generative Models

- [x] a. GraphRNN · [Note](notes/18_graphrnn.md) · [Lecture](lectures/18_graphrnn.md) · [Notebook](notebooks/18_graphrnn.ipynb)
- [x] b. GRAN · [Note](notes/19_gran.md) · [Lecture](lectures/19_gran.md) · [Notebook](notebooks/19_gran.ipynb)
- [x] c. MolGAN · [Note](notes/20_molgan.md) · [Lecture](lectures/20_molgan.md) · [Notebook](notebooks/20_molgan.ipynb)
- [x] d. JT-VAE · [Note](notes/21_jt_vae.md) · [Lecture](lectures/21_jt_vae.md) · [Notebook](notebooks/21_jt_vae.ipynb)
- [x] e. GDSS · [Note](notes/22_gdss.md) · [Lecture](lectures/22_gdss.md) · [Notebook](notebooks/22_gdss.ipynb)
- [x] f. DiGress · [Note](notes/23_digress.md) · [Lecture](lectures/23_digress.md) · [Notebook](notebooks/23_digress.ipynb)

### 5. Combinatorial Optimization on Graphs

- [x] a. Pointer Networks · [Note](notes/24_pointer_networks.md) · [Lecture](lectures/24_pointer_networks.md) · [Notebook](notebooks/24_pointer_networks.ipynb)
- [x] b. Attention Model for VRP · [Note](notes/25_attention_vrp.md) · [Lecture](lectures/25_attention_vrp.md) · [Notebook](notebooks/25_attention_vrp.ipynb)
- [x] c. POMO · [Note](notes/26_pomo.md) · [Lecture](lectures/26_pomo.md) · [Notebook](notebooks/26_pomo.ipynb)
- [x] d. NeuroLKH · [Note](notes/27_neurolkh.md) · [Lecture](lectures/27_neurolkh.md) · [Notebook](notebooks/27_neurolkh.ipynb)
- [x] e. GNN-based SAT Solving · [Note](notes/28_gnn_sat.md) · [Lecture](lectures/28_gnn_sat.md) · [Notebook](notebooks/28_gnn_sat.ipynb)

## GNN architecture lessons

The [Unit 2 overview](notes/07_gnn_families.md) compares message passing rules on a common graph. For the full architecture list referenced by entry 2a, continue with these existing Module 06 lessons.

| Architecture | Module 06 materials |
|---|---|
| GCN | [Note](../06_deep_learning/notes/46_gcn.md) · [Lecture](../06_deep_learning/lectures/46_gcn.md) · [Notebook](../06_deep_learning/notebooks/46_gcn.ipynb) |
| GAT and GATv2 | [Note](../06_deep_learning/notes/47_gat.md) · [Lecture](../06_deep_learning/lectures/47_gat.md) · [Notebook](../06_deep_learning/notebooks/47_gat.ipynb) |
| GraphSAGE | [Note](../06_deep_learning/notes/48_graphsage.md) · [Lecture](../06_deep_learning/lectures/48_graphsage.md) · [Notebook](../06_deep_learning/notebooks/48_graphsage.ipynb) |
| MPNN | [Note](../06_deep_learning/notes/49_mpnn.md) · [Lecture](../06_deep_learning/lectures/49_mpnn.md) · [Notebook](../06_deep_learning/notebooks/49_mpnn.ipynb) |
| GIN | [Note](../06_deep_learning/notes/50_gin.md) · [Lecture](../06_deep_learning/lectures/50_gin.md) · [Notebook](../06_deep_learning/notebooks/50_gin.ipynb) |
| Temporal Graph Networks | [Note](../06_deep_learning/notes/51_temporal_graphs.md) · [Lecture](../06_deep_learning/lectures/51_temporal_graphs.md) · [Notebook](../06_deep_learning/notebooks/51_temporal_graphs.ipynb) |
| Graph Transformers, Graphormer and GPS | [Note](../06_deep_learning/notes/52_graph_transformers.md) · [Lecture](../06_deep_learning/lectures/52_graph_transformers.md) · [Notebook](../06_deep_learning/notebooks/52_graph_transformers.ipynb) |
