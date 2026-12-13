import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(
    page_title="RL GridWorld Sandbox | Q-Learning & SARSA Simulator",
    layout="wide",
)

st.markdown(
    """
    <style>
    .block-container { padding-top: 1.4rem; }
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("Reinforcement Learning GridWorld Sandbox")
st.caption(
    "Interactive Markov Decision Process (MDP) & Temporal-Difference Learning Simulator: "
    "compare Q-Learning (Off-Policy) vs. SARSA (On-Policy), inspect state-value heatmaps, "
    "and trace learned optimal policy arrows."
)

# --- Sidebar Controls ---
with st.sidebar:
    st.header("1. Environment Layout")
    preset_map = st.selectbox(
        "Grid Scenario",
        ["Cliff Walking (Classic)", "Hazard Maze", "Slippery Bridge"],
    )
    grid_size = st.slider("Grid Dimension (N x N)", 5, 8, 6)
    slip_prob = st.slider("Stochastic Slip Probability", 0.0, 0.40, 0.10, step=0.05)

    st.header("2. Reward Shaping")
    goal_reward = st.number_input("Goal Reward (+)", value=10.0, step=1.0)
    hazard_penalty = st.number_input("Lava / Cliff Penalty (-)", value=-10.0, step=1.0)
    step_cost = st.slider("Living Step Penalty", -1.0, -0.01, -0.10, step=0.05)

    st.header("3. RL Agent Hyperparameters")
    algorithm = st.selectbox("TD Control Algorithm", ["Q-Learning (Off-Policy)", "SARSA (On-Policy)"])
    alpha = st.slider("Learning Rate (α)", 0.05, 1.0, 0.25, step=0.05)
    gamma = st.slider("Discount Factor (γ)", 0.50, 0.99, 0.95, step=0.01)
    epsilon = st.slider("Exploration Rate (ε)", 0.01, 0.60, 0.15, step=0.05)
    episodes = st.slider("Training Episodes", 100, 3000, 800, step=100)
    seed = st.number_input("Random Seed", value=42, step=1)


# --- Environment Builder ---
def build_environment(n: int, scenario: str):
    start = (n - 1, 0)
    goal = (n - 1, n - 1) if scenario == "Cliff Walking (Classic)" else (0, n - 1)
    walls = set()
    hazards = set()

    if scenario == "Cliff Walking (Classic)":
        for c in range(1, n - 1):
            hazards.add((n - 1, c))
        if n >= 6:
            walls.add((n - 3, 2))
            walls.add((n - 3, n - 3))
    elif scenario == "Hazard Maze":
        for r in range(1, n - 1):
            if r != n // 2:
                walls.add((r, 1))
        for r in range(0, n - 2):
            if r != 1:
                walls.add((r, n - 2))
        hazards.add((n // 2, n // 2))
        hazards.add((1, n // 2))
        if n >= 6:
            hazards.add((n - 2, n // 2 + 1))
    else:  # Slippery Bridge
        mid = n // 2
        for r in range(n):
            if r not in (mid - 1, mid):
                hazards.add((r, mid))
        walls.add((0, 1))
        walls.add((n - 1, n - 2))

    walls.discard(start)
    walls.discard(goal)
    hazards.discard(start)
    hazards.discard(goal)
    return start, goal, walls, hazards


# Actions: 0=Up, 1=Right, 2=Down, 3=Left
ACTIONS = [(-1, 0), (0, 1), (1, 0), (0, -1)]
ACTION_ARROWS = ["↑", "→", "↓", "←"]


def step_env(state, action, n, start, goal, walls, hazards, slip, r_goal, r_haz, r_step, rng):
    if rng.random() < slip:
        perp = [(action - 1) % 4, (action + 1) % 4]
        actual_action = perp[rng.integers(0, 2)]
    else:
        actual_action = action

    dr, dc = ACTIONS[actual_action]
    nr, nc = state[0] + dr, state[1] + dc

    if nr < 0 or nr >= n or nc < 0 or nc >= n or (nr, nc) in walls:
        nr, nc = state

    next_state = (nr, nc)
    if next_state == goal:
        return next_state, r_goal, True
    if next_state in hazards:
        return next_state, r_haz, True
    return next_state, r_step, False


def choose_action(q_table, state, eps, rng):
    if rng.random() < eps:
        return int(rng.integers(0, 4))
    q_vals = q_table[state[0], state[1]]
    max_q = np.max(q_vals)
    best_actions = np.flatnonzero(np.isclose(q_vals, max_q))
    return int(rng.choice(best_actions))


@st.cache_data
def train_agent(n, scenario, slip, r_goal, r_haz, r_step, algo, lr, disc, eps, n_ep, rng_seed):
    rng = np.random.default_rng(rng_seed)
    start, goal, walls, hazards = build_environment(n, scenario)
    q_table = np.zeros((n, n, 4), dtype=float)

    ep_rewards = []
    ep_steps = []
    successes = 0
    max_steps = n * n * 6

    for _ in range(n_ep):
        state = start
        action = choose_action(q_table, state, eps, rng)
        total_reward = 0.0
        steps = 0

        for _ in range(max_steps):
            next_state, reward, done = step_env(
                state, action, n, start, goal, walls, hazards, slip, r_goal, r_haz, r_step, rng
            )
            total_reward += reward
            steps += 1

            if algo.startswith("Q-Learning"):
                target = reward if done else reward + disc * np.max(q_table[next_state[0], next_state[1]])
                q_table[state[0], state[1], action] += lr * (target - q_table[state[0], state[1], action])
                next_action = choose_action(q_table, next_state, eps, rng)
            else:  # SARSA
                next_action = choose_action(q_table, next_state, eps, rng)
                target = reward if done else reward + disc * q_table[next_state[0], next_state[1], next_action]
                q_table[state[0], state[1], action] += lr * (target - q_table[state[0], state[1], action])

            state = next_state
            action = next_action

            if done:
                if state == goal:
                    successes += 1
                break

        ep_rewards.append(total_reward)
        ep_steps.append(steps)

    # Extract greedy path from start
    greedy_path = [start]
    curr = start
    visited = {start}
    for _ in range(n * n):
        if curr == goal:
            break
        best_a = int(np.argmax(q_table[curr[0], curr[1]]))
        dr, dc = ACTIONS[best_a]
        nr, nc = curr[0] + dr, curr[1] + dc
        if 0 <= nr < n and 0 <= nc < n and (nr, nc) not in walls:
            curr = (nr, nc)
            greedy_path.append(curr)
            if curr in visited or curr in hazards:
                break
            visited.add(curr)
        else:
            break

    return q_table, ep_rewards, ep_steps, successes, start, goal, walls, hazards, greedy_path


q_table, ep_rewards, ep_steps, successes, start, goal, walls, hazards, greedy_path = train_agent(
    grid_size,
    preset_map,
    slip_prob,
    goal_reward,
    hazard_penalty,
    step_cost,
    algorithm,
    alpha,
    gamma,
    epsilon,
    episodes,
    int(seed),
)

# --- Top KPI Strip ---
recent_window = max(1, episodes // 10)
avg_recent_reward = float(np.mean(ep_rewards[-recent_window:]))
avg_recent_steps = float(np.mean(ep_steps[-recent_window:]))
success_rate = (successes / episodes) * 100.0
reached_goal_greedy = greedy_path[-1] == goal

k1, k2, k3, k4 = st.columns(4)
k1.metric("Final 10% Avg Return", f"{avg_recent_reward:.2f}")
k2.metric("Goal Success Rate", f"{success_rate:.1f}%")
k3.metric("Avg Steps (Last 10%)", f"{avg_recent_steps:.1f}")
k4.metric("Greedy Policy Status", "Optimal Path Found" if reached_goal_greedy else "Suboptimal / Blocked")

st.divider()

# --- Main Visualization Row ---
left_col, right_col = st.columns([1.15, 1])

with left_col:
    st.subheader("Learned State-Value Heatmap V(s) & Optimal Policy π(s)")
    v_grid = np.max(q_table, axis=2)
    z_display = v_grid.copy()
    annotations = []
    path_set = set(greedy_path)

    for r in range(grid_size):
        for c in range(grid_size):
            pos = (r, c)
            if pos in walls:
                z_display[r, c] = np.nan
                label = "WALL"
                font_color = "#1e293b"
            elif pos in hazards:
                z_display[r, c] = hazard_penalty
                label = f"LAVA<br>({hazard_penalty:.0f})"
                font_color = "white"
            elif pos == goal:
                z_display[r, c] = goal_reward
                label = f"GOAL<br>(+{goal_reward:.0f})"
                font_color = "white"
            else:
                best_act = int(np.argmax(q_table[r, c]))
                arrow = ACTION_ARROWS[best_act]
                tag = "START " if pos == start else ""
                star = "★" if pos in path_set else ""
                label = f"<b>{tag}{arrow}{star}</b><br>{v_grid[r, c]:.2f}"
                font_color = "black"

            annotations.append(
                dict(
                    x=c,
                    y=r,
                    text=label,
                    showarrow=False,
                    font=dict(size=12, color=font_color),
                )
            )

    fig_grid = go.Figure(
        data=go.Heatmap(
            z=z_display,
            colorscale="RdYlGn",
            zmin=hazard_penalty,
            zmax=goal_reward,
            showscale=True,
            colorbar=dict(title="State Value V(s)"),
            xgap=3,
            ygap=3,
        )
    )

    if len(greedy_path) > 1:
        fig_grid.add_trace(
            go.Scatter(
                x=[p[1] for p in greedy_path],
                y=[p[0] for p in greedy_path],
                mode="lines",
                name="Greedy Trajectory",
                line=dict(color="#1d4ed8", width=4, dash="dot"),
            )
        )

    fig_grid.update_layout(
        height=470,
        margin=dict(l=10, r=10, t=10, b=10),
        annotations=annotations,
        yaxis=dict(autorange="reversed", tickmode="linear", dtick=1, title="Row"),
        xaxis=dict(tickmode="linear", dtick=1, title="Column"),
        plot_bgcolor="#334155",
    )
    st.plotly_chart(fig_grid, use_container_width=True)
    st.caption("Arrows show greedy action argmax Q(s, a); ★ and dotted blue line trace the final greedy rollout from START.")

with right_col:
    st.subheader("Episode Reward & Convergence Curve")
    window = max(5, episodes // 25)
    rolling_rewards = pd.Series(ep_rewards).rolling(window=window, min_periods=1).mean()

    fig_rew = go.Figure()
    fig_rew.add_trace(
        go.Scatter(
            x=list(range(1, episodes + 1)),
            y=ep_rewards,
            mode="lines",
            name="Raw Episode Return",
            line=dict(color="rgba(148, 163, 184, 0.35)", width=1),
        )
    )
    fig_rew.add_trace(
        go.Scatter(
            x=list(range(1, episodes + 1)),
            y=rolling_rewards,
            mode="lines",
            name=f"Moving Avg ({window}-ep)",
            line=dict(color="#2563eb", width=2.5),
        )
    )
    fig_rew.update_layout(
        height=230,
        margin=dict(l=10, r=10, t=10, b=10),
        xaxis_title="Training Episode",
        yaxis_title="Cumulative Return",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    st.plotly_chart(fig_rew, use_container_width=True)

    st.subheader("Steps per Episode (Path Efficiency)")
    rolling_steps = pd.Series(ep_steps).rolling(window=window, min_periods=1).mean()
    fig_steps = go.Figure()
    fig_steps.add_trace(
        go.Scatter(
            x=list(range(1, episodes + 1)),
            y=rolling_steps,
            mode="lines",
            name="Avg Steps to Terminal State",
            line=dict(color="#059669", width=2.5),
            fill="tozeroy",
        )
    )
    fig_steps.update_layout(
        height=210,
        margin=dict(l=10, r=10, t=10, b=10),
        xaxis_title="Training Episode",
        yaxis_title="Steps Taken",
    )
    st.plotly_chart(fig_steps, use_container_width=True)

# --- Q-Table Inspector ---
with st.expander("Inspect Learned State-Action Q-Table Values"):
    rows = []
    for r in range(grid_size):
        for c in range(grid_size):
            if (r, c) not in walls:
                q_vals = q_table[r, c]
                rows.append(
                    {
                        "State (Row, Col)": f"({r}, {c})",
                        "Up (↑)": round(float(q_vals[0]), 3),
                        "Right (→)": round(float(q_vals[1]), 3),
                        "Down (↓)": round(float(q_vals[2]), 3),
                        "Left (←)": round(float(q_vals[3]), 3),
                        "Best Policy": ACTION_ARROWS[int(np.argmax(q_vals))],
                    }
                )
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
