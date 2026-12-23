# Reinforcement learning · Revision guide

[Module index](README.md) · [One fork, three decisions](#one-fork-three-decisions) · [Evaluation](#evaluating-an-agent) · [Topic index](#topic-index)

## Notation

A capital letter such as $S_t$ denotes a random variable. Its observed value is $s_t$. Use column vectors for probabilities and values unless a transpose is shown. Each lesson defines any changes in notation.

| Symbol | Meaning |
|---|---|
| $t,T,H$ | Time index, number of transitions and planning horizon. The first decision is at time zero. |
| $S_t,A_t,R_{t+1},S_{t+1}$ | Current state, chosen action, reward received after the action and successor. Some batch formulas write $r_t$ for this same transition reward. |
| $n,m,B$ | Number of states, actions and sampled transitions in a batch, respectively. |
| $\pi(a\mid s),\Pi$ | Conditional action probability and the $n\times m$ matrix of all probabilities. Each row sums to one. |
| $P_a(i,j)$ | Probability of moving from state $i$ to $j$ when taking action $a$. |
| $\mu,r_a$ | Initial state distribution and mean immediate rewards for one action, both $n\times1$. |
| $G_t,\gamma$ | Return $\sum_{k\ge0}\gamma^k R_{t+k+1}$ and per-step discount. Stop at a terminal transition in an episode. |
| $V^\pi,Q^\pi,A^\pi$ | State value, action value and advantage. An asterisk denotes optimal control. |
| $\alpha,\eta,\theta$ | Step sizes and model parameters. In entropy-regularized methods $\alpha$ can instead denote temperature. |
| $d,\delta$ | True terminal indicator and temporal-difference error $r+\gamma(1-d)V(s')-V(s)$. |
| $E,\nabla,\arg\max$ | Expectation, gradient with respect to parameters, and the input attaining a maximum. |
| $I,\mathbf1,e_i$ | Identity, column of ones and a unit column with one at index $i$. |
| $\odot,\operatorname{diag},\top$ | Entrywise product, construction of a diagonal matrix from a vector and transpose. |
| $\lVert v\rVert_\infty,\lVert A\rVert_F$ | Largest absolute vector entry and square root of the sum of squared matrix entries. |
| $\operatorname{KL}(p\Vert q)$ | Relative entropy $\sum_i p_i\log(p_i/q_i)$ on common support. Logs are natural. |

## One fork, three decisions

Imagine two decision states and an absorbing terminal. Rewards appear on the arrows. Use discount $\gamma=.9$.

~~~text
                              +-- good exit (+2) --> end
start -- continue (0) --> fork
  |                           +-- wrong exit (-4) -> end
  +----- stop (+1) --------------------------------> end
~~~

### 1. What should the best driver do?

The fork's best return is 2. Continuing has value $0+.9(2)=1.8$, so a driver who can guarantee the best action continues. This is the greedy target in [Q-learning](lectures/11_q_learning.md).

### 2. How does a mistake change the decision?

Let $p$ be the probability of taking the wrong exit. The fork value becomes $2(1-p)-4p=2-6p$. From the start the two returns tie when

$$
1=.9(2-6p),\qquad p=\frac4{27}\approx.148.
$$

For $p=.2$ the continue value is .72. A driver with this fixed mistake rate should stop. [SARSA](lectures/12_sarsa.md) samples the next choice from the behavior policy, so this risk enters the target. Under two-action epsilon-greedy behavior with a unique greedy action, the wrong-action probability is $\epsilon/2$ because a random draw can also select the best action.

### 3. Can we check the answer with a linear system?

Fix the first choice to continue and the mistake probability to .2. Use state order start, fork, end. The reward column averages over the two exits. The terminal state gives zero reward forever.

$$
P_\pi=\begin{bmatrix}0&1&0\\0&0&1\\0&0&1\end{bmatrix},
\quad r_\pi=\begin{bmatrix}0\\.8\\0\end{bmatrix},
\quad (I-.9P_\pi)V^\pi=r_\pi.
$$

The bottom equation is $.1V_3=0$. Substitution into the second gives $V_2=.8$. The first then gives $V_1=.72$. This policy evaluation assumes the first action is fixed. The planner can still compare it with stopping and improve the policy.

## Which update am I looking at?

Let $b=\gamma(1-d)$. Read each expression as a target after one sampled transition.

| Method | Target | What determines the continuation? |
|---|---|---|
| State-value TD | $r+bV(s')$ | The current state-value estimate |
| SARSA | $r+bQ(s',a')$ | The actual next action drawn from behavior |
| Expected SARSA | $r+b\sum_a\pi(a\mid s')Q(s',a)$ | The policy-weighted row |
| Q-learning | $r+b\max_a Q(s',a)$ | The best estimated action |
| Double DQN | $r+b Q_{\rm target}(s',\arg\max_a Q_{\rm online}(s',a))$ | Separate selector and evaluator |
| DDPG | $r+bQ^-(s',\mu^-(s'))$ | Lagged continuous actor and critic |

A terminal transition still receives its reward. If a time limit merely interrupts a continuing task, bootstrap from the final observation before reset. For a true finite-horizon task, include time remaining in the state.

## Evaluating an agent

- **Exact examples.** Compare values with a direct solve or a known fixed point. A backup residual is useful only for the operator you actually intended to solve.
- **Learning curves.** Distinguish reward during exploration from performance of a frozen policy. Compare settings at the same number of real interactions and report planning or replay work separately.
- **Independent evidence.** Split by episode or trajectory before fitting representations, dynamics or preprocessing. For online RL, collect new evaluation episodes without updating parameters. Reserve fresh seeds for final checks and report variation across seeds. A single plotted run illustrates behavior.
- **Model-based experiments.** Report both one-step error and recursive rollout error. Use real held-out transitions for evaluation. Generated samples are not independent evidence of real-world performance.
- **Offline evaluation.** A policy cannot be evaluated credibly on a never-logged action using the log alone. Diagnose coverage before comparing estimates. The safe RL exercise constrains expected cost in a toy decision and offers no deployment guarantee.

## Topic index

| Topic | Question to answer without looking | Worked extension |
|---|---|---|
| [Markov Decision Processes (MDP)](notes/01_mdp.md) | What information should a robot remember before deciding? | [How many discounted visits go to each state?](lectures/01_mdp.md) |
| [Bellman Equations (optimality & expectation)](notes/02_bellman_equations.md) | How can one step account for an infinite future? | [Can we solve the example without iteration?](lectures/02_bellman_equations.md) |
| [Policy vs Value Functions (V★, Q★, A★)](notes/03_policy_value_functions.md) | Does a good action always have positive advantage? | [How much does an improved policy gain?](lectures/03_policy_value_functions.md) |
| [Exploration vs Exploitation (epsilon-greedy, UCB, Thompson Sampling)](notes/04_exploration_exploitation.md) | Why try a choice that currently looks worse? | [Where does a square-root confidence bonus come from?](lectures/04_exploration_exploitation.md) |
| [Reward Shaping & Potential-Based Shaping](notes/05_reward_shaping.md) | Can a hint change the best route? | [Do shaped action values preserve advantages?](lectures/05_reward_shaping.md) |
| [Discount Factor (gamma)](notes/06_discount_factor.md) | How long is the future worth waiting for? | [Which reward times matter most?](lectures/06_discount_factor.md) |
| [Partially Observable MDP (POMDP)](notes/07_pomdp.md) | How do we act when the state cannot be seen? | [How much is the warning lamp worth?](lectures/07_pomdp.md) |
| [Multi-Armed Bandits (stationary & non-stationary)](notes/08_multi_armed_bandits.md) | When should a learner forget old rewards? | [What noise remains after many pulls?](lectures/08_multi_armed_bandits.md) |
| [Contextual Bandits](notes/09_contextual_bandits.md) | How should the best action depend on the current customer? | [Why does the uncertainty shrink most along the observed direction?](lectures/09_contextual_bandits.md) |
| [Monte Carlo Tree Search (MCTS)](notes/10_mcts.md) | Which branch deserves the next simulation? | [Can the first few simulations prefer the wrong branch?](lectures/10_mcts.md) |
| [Q-Learning](notes/11_q_learning.md) | Can a learner explore while estimating the return of greedy decisions? | [What is the fixed point at the fork?](lectures/11_q_learning.md) |
| [SARSA](notes/12_sarsa.md) | How much does a risky second choice cost an exploring agent? | [What variance does Expected SARSA remove?](lectures/12_sarsa.md) |
| [Double Q-Learning](notes/13_double_q_learning.md) | Why do equally good actions look too valuable? | [What if both tables share estimation noise?](lectures/13_double_q_learning.md) |
| [Deep Q-Networks (DQN)](notes/14_dqn.md) | How can one update change many state values? | [How does a finite buffer change the fitted problem?](lectures/14_dqn.md) |
| [Double DQN](notes/15_double_dqn.md) | If DQN has two networks, why does it still overestimate? | [When can the smaller target be worse?](lectures/15_double_dqn.md) |
| [Dueling DQN](notes/16_dueling_dqn.md) | What should a network learn when most actions are interchangeable? | [What is the rank of the advantage branch?](lectures/16_dueling_dqn.md) |
| [Prioritized Experience Replay](notes/17_prioritized_replay.md) | What changes when a replay buffer favors surprises? | [Which sampling distribution minimizes gradient variance?](lectures/17_prioritized_replay.md) |
| [Rainbow DQN](notes/18_rainbow.md) | Where do the six improvements to DQN enter a single update? | [How does a multi-step target transmit a delayed reward?](lectures/18_rainbow.md) |
| [C51 (Distributional RL)](notes/19_c51.md) | What can a mean return hide? | [How does the projection affect the mean outside the grid?](lectures/19_c51.md) |
| [IQN (Implicit Quantile Networks)](notes/20_iqn.md) | Can one network learn every percentile of a return? | [How does the quantile objective become a matrix calculation?](lectures/20_iqn.md) |
| [REINFORCE (Monte Carlo Policy Gradients)](notes/21_reinforce.md) | How can a policy learn when the environment has no derivative? | [How can we check the policy gradient exactly?](lectures/21_reinforce.md) |
| [Actor-Critic (A2C / A3C)](notes/22_actor_critic.md) | Can the actor learn before the episode ends? | [How can we interpolate between one-step and full-return feedback?](lectures/22_actor_critic.md) |
| [Proximal Policy Optimization (PPO)](notes/23_ppo.md) | When does a policy update stop receiving extra credit? | [Can we reuse an old batch without changing the objective at a state?](lectures/23_ppo.md) |
| [Trust Region Policy Optimization (TRPO)](notes/24_trpo.md) | How far should a policy move in a direction that improves reward? | [Why is the score covariance a curvature matrix?](lectures/24_trpo.md) |
| [Soft Actor-Critic (SAC)](notes/25_sac.md) | How much reward is worth giving up to keep options open? | [What does the soft value measure?](lectures/25_sac.md) |
| [Deterministic Policy Gradient (DPG)](notes/26_dpg.md) | Can a policy improve without computing an action probability? | [Why is the actor derivative a transpose product?](lectures/26_dpg.md) |
| [Deep Deterministic Policy Gradient (DDPG)](notes/27_ddpg.md) | How can the critic learn when maximizing over actions is expensive? | [What fixed point should the scalar critic reach?](lectures/27_ddpg.md) |
| [TD3 (Twin Delayed DDPG)](notes/28_td3.md) | What if an actor discovers a mistake in its critic? | [What does smoothing do to local curvature?](lectures/28_td3.md) |
| [Dyna-Q](notes/29_dyna_q.md) | How can one real reward improve decisions several steps earlier? | [When does one sequence of planning updates suffice?](lectures/29_dyna_q.md) |
| [World Models](notes/30_world_models.md) | Does a good next-frame prediction make a good simulator? | [Can a single observation recover a hidden velocity?](lectures/30_world_models.md) |
| [Model Predictive Control (MPC)](notes/31_mpc.md) | Why solve for ten actions if we will execute only one? | [What does the two-step optimal plan look like?](lectures/31_mpc.md) |
| [AlphaZero / MuZero](notes/32_alphazero_muzero.md) | What must a planner know to search beyond the next action? | [How does a search tree produce a supervised target?](lectures/32_alphazero_muzero.md) |
| [Dreamer](notes/33_dreamer.md) | How can imagined experience train an actor? | [How can model bias change the actor even with perfect optimization?](lectures/33_dreamer.md) |
| [MBPO](notes/34_mbpo.md) | Where should a learned simulator start and stop? | [How can a model ensemble express two types of uncertainty?](lectures/34_mbpo.md) |
| [Inverse Reinforcement Learning (IRL)](notes/35_inverse_rl.md) | Can an expert's choices tell us what the expert rewards? | [Can we solve for weights directly in this example?](lectures/35_inverse_rl.md) |
| [Imitation Learning](notes/36_imitation_learning.md) | Why can a policy with low test error leave the road? | [How does an expert policy correct a perturbation?](lectures/36_imitation_learning.md) |
| [Hierarchical RL](notes/37_hierarchical_rl.md) | How do we discount a choice that takes several steps? | [Does the option backup remain a contraction?](lectures/37_hierarchical_rl.md) |
| [Multi-Agent RL (MARL)](notes/38_multi_agent_rl.md) | Why does the environment change while both learners improve? | [How expensive is a joint action table?](lectures/38_multi_agent_rl.md) |
| [Safe RL](notes/39_safe_rl.md) | Does meeting an average budget rule out individual violations? | [Which multiplier supports the optimal randomized solution?](lectures/39_safe_rl.md) |
| [Offline RL (Batch RL)](notes/40_offline_rl.md) | How can an action with no data win a greedy comparison? | [Why does a one-step importance estimate need overlap?](lectures/40_offline_rl.md) |
| [Goal-Conditioned RL](notes/41_goal_conditioned_rl.md) | Can a failed attempt teach us how to reach a different goal? | [How many useful relabels can a trajectory supply?](lectures/41_goal_conditioned_rl.md) |
