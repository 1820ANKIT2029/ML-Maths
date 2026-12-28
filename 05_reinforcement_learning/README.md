# Module 05 · Reinforcement Learning

**41 study notes · 41 lectures · 41 Colab problem sets · 82 diagrams**  
Syllabus pages 3–4 · [Revision guide](REVISION.md) · [Notation](REVISION.md#notation) · [All topics](#syllabus-checklist)

[Independent problem · What the logs cannot identify](../exercises/README.md#05-what-the-logs-cannot-identify) · [Create a blank notebook](../tools/PRACTICE.md) · [Proof audit](../audit/05.md)

A courier can stop and earn **one** credit or continue to a fork. The best exit earns **two**. A mistaken turn costs **four**. Before choosing, ask who controls the next turn. A perfectly greedy driver and one who takes a wrong turn one time in five should make different decisions today.

Start with the [worked fork example](REVISION.md#one-fork-three-decisions), then try the [Q-learning](notebooks/11_q_learning.ipynb) and [SARSA](notebooks/12_sarsa.ipynb) problem sets. Both use the same numbers. Change the mistake probability and predict where the decisions switch.

## Core reading path

The sequence follows the main questions in [Stanford CS229, Autumn 2018, lectures 16–19](https://cs229.stanford.edu/syllabus-autumn2018.html). The [course archive](https://github.com/maxim5/cs229-2018-autumn) inspired the lecture and exercise format. These examples are original. The full checklist also covers modern algorithms beyond the 2018 course.

| Study question | Read in order | Worked investigation |
|---|---|---|
| What information must the agent keep? | [MDPs](lectures/01_mdp.md) → [Discounting](lectures/06_discount_factor.md) → [Values and policies](lectures/03_policy_value_functions.md) | [Propagate the battery distribution](notebooks/01_mdp.ipynb) |
| How do we plan with a known model? | [Bellman equations](lectures/02_bellman_equations.md) → [Quadratic control and MPC](lectures/31_mpc.md) | [Compare policy and value iteration](notebooks/02_bellman_equations.ipynb) |
| What changes when only samples are available? | [Q-learning](lectures/11_q_learning.md) → [SARSA](lectures/12_sarsa.md) → [Value approximation](lectures/14_dqn.md) | [Fit a neural critic against exact Q-values](notebooks/14_dqn.ipynb) |
| How can we optimize decisions directly? | [REINFORCE](lectures/21_reinforce.md) → [Actor-critic](lectures/22_actor_critic.md) | [Check the gradient by enumeration](notebooks/21_reinforce.ipynb) |
| What if we cannot observe the state? | [Belief updates](lectures/07_pomdp.md) → [World models](lectures/30_world_models.md) | [Interpret a sequence of noisy warnings](notebooks/07_pomdp.ipynb) |

The [MDP lecture](lectures/01_mdp.md) links to Stanford's Reinforcement Learning and Control notes. The control lesson here derives a finite-horizon quadratic solve and a scalar regulator. A full treatment of linear quadratic Gaussian control is outside this checklist.

## How to study a topic

1. Open the study note and answer the first question in words. Trace the flow diagram before looking at the equations.
2. In the lecture, check the dimensions in section 2. Cover the result of the matrix illustration in section 3 and multiply the highlighted row and column. Section 4 extends the example with two arguments.
3. Open the notebook [locally in JupyterLab](../README.md#run-the-material) or upload it to Google Colab. Use a CPU runtime and work from top to bottom. Each problem set creates its data locally and uses NumPy and Matplotlib. Topics 14, 15, 20, 27 and 33 also use PyTorch.
4. Derive the written answer in (a), check the matrix product in (b) and attempt your own implementation in (c). Predict the plot before running (d). In (e), compare the result with the prediction and try the extension.

![Policy transition matrix applied to a value column.](diagrams/matrix/02_bellman_equations.svg)

Here the first row gives half the value of each successor. To make the Bellman backup, discount this average **once** and add today's reward. The matrix product alone is only the continuation.

## What the experiments establish

Seven problem sets include a second practice loop. Try [Double Q-learning](notebooks/13_double_q_learning.ipynb), [Double DQN](notebooks/15_double_dqn.ipynb) and [prioritized replay](notebooks/17_prioritized_replay.ipynb) to study changes to the critic. Then compare policy updates in [PPO](notebooks/23_ppo.ipynb), [SAC](notebooks/25_sac.ipynb), [TD3](notebooks/28_td3.ipynb) and [constrained RL](notebooks/39_safe_rl.ipynb).

Each problem set studies a specific decision, derivation or update. The tabular examples include exact solutions and small learning loops. Larger systems are broken into inspectable components. For example, the Rainbow exercise starts with supplied network outputs, the AlphaZero/MuZero comparison studies root search and policy distillation, and the Dreamer exercise differentiates through a fixed latent simulator. These experiments do not reproduce full benchmark training.

For a learning experiment, keep evaluation episodes separate from data used to update the policy. For a controlled numerical exercise, compare the calculation with an exact value or a known limiting case. The [evaluation guide](REVISION.md#evaluating-an-agent) explains how to distinguish the two.

## Further study

- [Stanford CS234](https://web.stanford.edu/class/cs234/) — Follow the lectures from policy evaluation to Q-learning and function approximation.
- [Hugging Face Deep RL Course](https://huggingface.co/learn/deep-rl-course/en/unit0/introduction) — Compare the Q-table in Unit 2 with the neural network that estimates action values in Unit 3.

## Syllabus checklist

### 1. Foundations

- [x] 1a · [Markov Decision Processes (MDP)](notes/01_mdp.md) · [Lecture](lectures/01_mdp.md) · [Problem set](notebooks/01_mdp.ipynb)
- [x] 1b · [Bellman Equations (optimality & expectation)](notes/02_bellman_equations.md) · [Lecture](lectures/02_bellman_equations.md) · [Problem set](notebooks/02_bellman_equations.ipynb)
- [x] 1c · [Policy vs Value Functions (V★, Q★, A★)](notes/03_policy_value_functions.md) · [Lecture](lectures/03_policy_value_functions.md) · [Problem set](notebooks/03_policy_value_functions.ipynb)
- [x] 1d · [Exploration vs Exploitation (epsilon-greedy, UCB, Thompson Sampling)](notes/04_exploration_exploitation.md) · [Lecture](lectures/04_exploration_exploitation.md) · [Problem set](notebooks/04_exploration_exploitation.ipynb)
- [x] 1e · [Reward Shaping & Potential-Based Shaping](notes/05_reward_shaping.md) · [Lecture](lectures/05_reward_shaping.md) · [Problem set](notebooks/05_reward_shaping.ipynb)
- [x] 1f · [Discount Factor (gamma)](notes/06_discount_factor.md) · [Lecture](lectures/06_discount_factor.md) · [Problem set](notebooks/06_discount_factor.ipynb)
- [x] 1g · [Partially Observable MDP (POMDP)](notes/07_pomdp.md) · [Lecture](lectures/07_pomdp.md) · [Problem set](notebooks/07_pomdp.ipynb)
- [x] 1h · [Multi-Armed Bandits (stationary & non-stationary)](notes/08_multi_armed_bandits.md) · [Lecture](lectures/08_multi_armed_bandits.md) · [Problem set](notebooks/08_multi_armed_bandits.ipynb)
- [x] 1i · [Contextual Bandits](notes/09_contextual_bandits.md) · [Lecture](lectures/09_contextual_bandits.md) · [Problem set](notebooks/09_contextual_bandits.ipynb)
- [x] 1j · [Monte Carlo Tree Search (MCTS)](notes/10_mcts.md) · [Lecture](lectures/10_mcts.md) · [Problem set](notebooks/10_mcts.ipynb)

### 2. Model-free value methods

- [x] 2a · [Q-Learning](notes/11_q_learning.md) · [Lecture](lectures/11_q_learning.md) · [Problem set](notebooks/11_q_learning.ipynb)
- [x] 2b · [SARSA](notes/12_sarsa.md) · [Lecture](lectures/12_sarsa.md) · [Problem set](notebooks/12_sarsa.ipynb)
- [x] 2c · [Double Q-Learning](notes/13_double_q_learning.md) · [Lecture](lectures/13_double_q_learning.md) · [Problem set](notebooks/13_double_q_learning.ipynb)
- [x] 2d · [Deep Q-Networks (DQN)](notes/14_dqn.md) · [Lecture](lectures/14_dqn.md) · [Problem set](notebooks/14_dqn.ipynb)
- [x] 2e · [Double DQN](notes/15_double_dqn.md) · [Lecture](lectures/15_double_dqn.md) · [Problem set](notebooks/15_double_dqn.ipynb)
- [x] 2f · [Dueling DQN](notes/16_dueling_dqn.md) · [Lecture](lectures/16_dueling_dqn.md) · [Problem set](notebooks/16_dueling_dqn.ipynb)
- [x] 2g · [Prioritized Experience Replay](notes/17_prioritized_replay.md) · [Lecture](lectures/17_prioritized_replay.md) · [Problem set](notebooks/17_prioritized_replay.ipynb)
- [x] 2h · [Rainbow DQN](notes/18_rainbow.md) · [Lecture](lectures/18_rainbow.md) · [Problem set](notebooks/18_rainbow.ipynb)
- [x] 2i · [C51 (Distributional RL)](notes/19_c51.md) · [Lecture](lectures/19_c51.md) · [Problem set](notebooks/19_c51.ipynb)
- [x] 2j · [IQN (Implicit Quantile Networks)](notes/20_iqn.md) · [Lecture](lectures/20_iqn.md) · [Problem set](notebooks/20_iqn.ipynb)

### 3. Model-free policy methods

- [x] 3a · [REINFORCE (Monte Carlo Policy Gradients)](notes/21_reinforce.md) · [Lecture](lectures/21_reinforce.md) · [Problem set](notebooks/21_reinforce.ipynb)
- [x] 3b · [Actor-Critic (A2C / A3C)](notes/22_actor_critic.md) · [Lecture](lectures/22_actor_critic.md) · [Problem set](notebooks/22_actor_critic.ipynb)
- [x] 3c · [Proximal Policy Optimization (PPO)](notes/23_ppo.md) · [Lecture](lectures/23_ppo.md) · [Problem set](notebooks/23_ppo.ipynb)
- [x] 3d · [Trust Region Policy Optimization (TRPO)](notes/24_trpo.md) · [Lecture](lectures/24_trpo.md) · [Problem set](notebooks/24_trpo.ipynb)
- [x] 3e · [Soft Actor-Critic (SAC)](notes/25_sac.md) · [Lecture](lectures/25_sac.md) · [Problem set](notebooks/25_sac.ipynb)
- [x] 3f · [Deterministic Policy Gradient (DPG)](notes/26_dpg.md) · [Lecture](lectures/26_dpg.md) · [Problem set](notebooks/26_dpg.ipynb)
- [x] 3g · [Deep Deterministic Policy Gradient (DDPG)](notes/27_ddpg.md) · [Lecture](lectures/27_ddpg.md) · [Problem set](notebooks/27_ddpg.ipynb)
- [x] 3h · [TD3 (Twin Delayed DDPG)](notes/28_td3.md) · [Lecture](lectures/28_td3.md) · [Problem set](notebooks/28_td3.ipynb)

### 4. Model-based methods

- [x] 4a · [Dyna-Q](notes/29_dyna_q.md) · [Lecture](lectures/29_dyna_q.md) · [Problem set](notebooks/29_dyna_q.ipynb)
- [x] 4b · [World Models](notes/30_world_models.md) · [Lecture](lectures/30_world_models.md) · [Problem set](notebooks/30_world_models.ipynb)
- [x] 4c · [Model Predictive Control (MPC)](notes/31_mpc.md) · [Lecture](lectures/31_mpc.md) · [Problem set](notebooks/31_mpc.ipynb)
- [x] 4d · [AlphaZero / MuZero](notes/32_alphazero_muzero.md) · [Lecture](lectures/32_alphazero_muzero.md) · [Problem set](notebooks/32_alphazero_muzero.ipynb)
- [x] 4e · [Dreamer](notes/33_dreamer.md) · [Lecture](lectures/33_dreamer.md) · [Problem set](notebooks/33_dreamer.ipynb)
- [x] 4f · [MBPO](notes/34_mbpo.md) · [Lecture](lectures/34_mbpo.md) · [Problem set](notebooks/34_mbpo.ipynb)

### 5. Advanced topics

- [x] 5a · [Inverse Reinforcement Learning (IRL)](notes/35_inverse_rl.md) · [Lecture](lectures/35_inverse_rl.md) · [Problem set](notebooks/35_inverse_rl.ipynb)
- [x] 5b · [Imitation Learning](notes/36_imitation_learning.md) · [Lecture](lectures/36_imitation_learning.md) · [Problem set](notebooks/36_imitation_learning.ipynb)
- [x] 5c · [Hierarchical RL](notes/37_hierarchical_rl.md) · [Lecture](lectures/37_hierarchical_rl.md) · [Problem set](notebooks/37_hierarchical_rl.ipynb)
- [x] 5d · [Multi-Agent RL (MARL)](notes/38_multi_agent_rl.md) · [Lecture](lectures/38_multi_agent_rl.md) · [Problem set](notebooks/38_multi_agent_rl.ipynb)
- [x] 5e · [Safe RL](notes/39_safe_rl.md) · [Lecture](lectures/39_safe_rl.md) · [Problem set](notebooks/39_safe_rl.ipynb)
- [x] 5f · [Offline RL (Batch RL)](notes/40_offline_rl.md) · [Lecture](lectures/40_offline_rl.md) · [Problem set](notebooks/40_offline_rl.ipynb)
- [x] 5g · [Goal-Conditioned RL](notes/41_goal_conditioned_rl.md) · [Lecture](lectures/41_goal_conditioned_rl.md) · [Problem set](notebooks/41_goal_conditioned_rl.ipynb)
