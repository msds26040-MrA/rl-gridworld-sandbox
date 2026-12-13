# Reinforcement Learning GridWorld Sandbox

An interactive Markov Decision Process (MDP) and Temporal-Difference Reinforcement Learning simulator built with **NumPy**, **Streamlit**, and **Plotly**. Inspired by OpenAI Gym / GridWorld visualizers, it allows users to compare **Q-Learning (Off-Policy)** and **SARSA (On-Policy)** under stochastic transition noise and custom reward shaping.

## Features
- **Custom Tabular TD Control Engine:** Implements both **Q-Learning** and **SARSA** with $\epsilon$-greedy exploration and stochastic transition slip dynamics from scratch in NumPy.
- **Benchmark MDP Scenarios:** Includes **Cliff Walking**, **Hazard Maze**, and **Slippery Bridge** environments with configurable grid dimensions and penalties.
- **Visual Policy & Value Diagnostics:**
  - Real-time state-value heatmap $V(s) = \max_a Q(s, a)$ overlaid with directional policy arrows ($\uparrow \downarrow \leftarrow \rightarrow$) and the final greedy rollout trajectory.
  - Cumulative episode return and path-efficiency convergence curves.
  - Full inspectable $Q(s, a)$ action-value table.

## Installation & Setup
```bash
git clone [https://github.com/](https://github.com/)<your-username>/rl-gridworld-sandbox.git
cd rl-gridworld-sandbox
pip install -r requirements.txt
streamlit run app.py
