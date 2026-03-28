import streamlit as st
import numpy as np
import random
import json
import time

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Q-Learning Self-Driving Car",
    page_icon="🚗",
    layout="wide",
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Orbitron:wght@400;700;900&family=Share+Tech+Mono&display=swap');

html, body, [class*="css"] {
    background-color: #0a0a0f !important;
    color: #e0e0e0;
}

h1, h2, h3 { font-family: 'Orbitron', sans-serif !important; }

.stApp { background: #0a0a0f; }

/* Metric cards */
div[data-testid="metric-container"] {
    background: linear-gradient(135deg, #0d1117 0%, #161b27 100%);
    border: 1px solid #00f5ff33;
    border-radius: 12px;
    padding: 16px;
    box-shadow: 0 0 20px #00f5ff11;
}
div[data-testid="metric-container"] label {
    color: #00f5ff !important;
    font-family: 'Share Tech Mono', monospace !important;
    font-size: 0.75rem !important;
    letter-spacing: 2px;
}
div[data-testid="metric-container"] div[data-testid="metric-value"] {
    color: #39ff14 !important;
    font-family: 'Orbitron', sans-serif !important;
    font-size: 1.4rem !important;
}

/* Sidebar */
section[data-testid="stSidebar"] {
    background: #0d1117 !important;
    border-right: 1px solid #00f5ff22;
}
section[data-testid="stSidebar"] .stSlider label,
section[data-testid="stSidebar"] p,
section[data-testid="stSidebar"] label {
    color: #aaccff !important;
    font-family: 'Share Tech Mono', monospace !important;
}

/* Buttons */
.stButton > button {
    background: linear-gradient(135deg, #00f5ff22, #0080ff22) !important;
    border: 1px solid #00f5ff !important;
    color: #00f5ff !important;
    font-family: 'Orbitron', sans-serif !important;
    border-radius: 8px !important;
    letter-spacing: 1px;
    transition: all 0.2s;
}
.stButton > button:hover {
    background: linear-gradient(135deg, #00f5ff44, #0080ff44) !important;
    box-shadow: 0 0 16px #00f5ff66 !important;
}

/* Game canvas area */
.game-container {
    background: #0d1117;
    border: 1px solid #00f5ff44;
    border-radius: 16px;
    padding: 8px;
    box-shadow: 0 0 40px #00f5ff0a;
}

/* Q-table display */
.qtable-cell {
    font-family: 'Share Tech Mono', monospace;
    font-size: 0.7rem;
}

/* Info box */
.info-box {
    background: #0d1117;
    border-left: 3px solid #00f5ff;
    border-radius: 0 8px 8px 0;
    padding: 12px 16px;
    margin: 8px 0;
    font-family: 'Share Tech Mono', monospace;
    font-size: 0.8rem;
    color: #aaccff;
}
.crash-box {
    border-left-color: #ff4444;
    color: #ff8888;
}
.success-box {
    border-left-color: #39ff14;
    color: #80ff60;
}

/* Progress bar track */
.stProgress > div > div {
    background-color: #00f5ff !important;
}
</style>
""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# GAME ENGINE
# ══════════════════════════════════════════════════════════════════════════════

GRID_W, GRID_H = 10, 10          # grid dimensions
ACTIONS = ["UP", "DOWN", "LEFT", "RIGHT"]
N_ACTIONS = len(ACTIONS)

OBSTACLES_POOL = [
    (1, 2), (2, 5), (3, 3), (4, 7), (5, 1),
    (6, 4), (7, 6), (8, 2), (9, 5), (3, 8),
    (5, 5), (7, 2), (1, 7), (8, 8), (4, 4),
]
GOAL = (9, 9)
START = (0, 0)


def get_state(pos):
    return pos[0] * GRID_H + pos[1]


def get_neighbors(pos):
    x, y = pos
    return {
        "UP":    (x - 1, y),
        "DOWN":  (x + 1, y),
        "LEFT":  (x, y - 1),
        "RIGHT": (x, y + 1),
    }


def is_valid(pos, obstacles):
    x, y = pos
    return 0 <= x < GRID_H and 0 <= y < GRID_W and pos not in obstacles


def step(pos, action, obstacles):
    neighbors = get_neighbors(pos)
    new_pos = neighbors[action]
    if not is_valid(new_pos, obstacles):
        # hit wall or obstacle
        return pos, -10, True
    if new_pos == GOAL:
        return new_pos, 100, True
    return new_pos, -1, False


def choose_action(Q, state, epsilon):
    if random.random() < epsilon:
        return random.randint(0, N_ACTIONS - 1)
    return int(np.argmax(Q[state]))


def update_q(Q, state, action, reward, next_state, alpha, gamma):
    best_next = np.max(Q[next_state])
    Q[state][action] += alpha * (reward + gamma * best_next - Q[state][action])


# ══════════════════════════════════════════════════════════════════════════════
# SESSION STATE INIT
# ══════════════════════════════════════════════════════════════════════════════

def init_state():
    n_states = GRID_W * GRID_H
    st.session_state.Q = np.zeros((n_states, N_ACTIONS))
    st.session_state.episode = 0
    st.session_state.total_reward = 0
    st.session_state.crashes = 0
    st.session_state.goals = 0
    st.session_state.car_pos = START
    st.session_state.path = [START]
    st.session_state.last_action = "—"
    st.session_state.last_reward = 0
    st.session_state.status = "READY"
    st.session_state.reward_history = []
    st.session_state.obstacles = OBSTACLES_POOL[:8]
    st.session_state.trained = False


if "Q" not in st.session_state:
    init_state()

# ══════════════════════════════════════════════════════════════════════════════
# SIDEBAR — HYPERPARAMETERS
# ══════════════════════════════════════════════════════════════════════════════

with st.sidebar:
    st.markdown("## ⚙️ PARAMETERS")
    st.markdown("---")
    alpha   = st.slider("Learning Rate (α)", 0.01, 1.0, 0.3, 0.01)
    gamma   = st.slider("Discount Factor (γ)", 0.1, 1.0, 0.9, 0.01)
    epsilon = st.slider("Exploration Rate (ε)", 0.0, 1.0, 0.2, 0.01)
    n_episodes = st.slider("Training Episodes", 50, 2000, 300, 50)
    n_obstacles = st.slider("Obstacle Count", 1, 15, 8, 1)
    st.markdown("---")
    st.markdown("### 🗺️ LEGEND")
    st.markdown("""
<div class='info-box'>
🟢 <b>START</b> (0,0)<br>
🏁 <b>GOAL</b> (9,9)<br>
🧱 <b>OBSTACLE</b><br>
🚗 <b>CAR</b> (current)<br>
🔵 <b>PATH</b> taken
</div>
""", unsafe_allow_html=True)
    st.markdown("---")
    st.markdown("### 📖 HOW IT WORKS")
    st.markdown("""
<div class='info-box'>
Q-Learning builds a reward table<br>
for every (state, action) pair.<br><br>
Car explores with ε-greedy policy,<br>
learns to avoid crashes, reach goal.<br><br>
After training, it follows the<br>
best learned path autonomously.
</div>
""", unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════════════════
# HEADER
# ══════════════════════════════════════════════════════════════════════════════

st.markdown("""
<h1 style='text-align:center; letter-spacing:4px; color:#00f5ff;
           text-shadow: 0 0 20px #00f5ff88; margin-bottom:4px;'>
  🚗 Q-LEARNING SELF-DRIVING CAR
</h1>
<p style='text-align:center; font-family: Share Tech Mono, monospace;
          color:#556688; letter-spacing:2px; margin-top:0;'>
  REINFORCEMENT LEARNING SIMULATION
</p>
""", unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════════════════
# CONTROL BUTTONS
# ══════════════════════════════════════════════════════════════════════════════

c1, c2, c3, c4 = st.columns(4)
train_btn  = c1.button("🧠 TRAIN AGENT",  use_container_width=True)
run_btn    = c2.button("▶️ RUN CAR",       use_container_width=True)
reset_btn  = c3.button("🔄 RESET",         use_container_width=True)
shuffle_btn= c4.button("🎲 NEW MAP",       use_container_width=True)

st.markdown("<div style='margin-top:16px'></div>", unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════════════════
# METRICS ROW
# ══════════════════════════════════════════════════════════════════════════════

m1, m2, m3, m4, m5 = st.columns(5)
m1.metric("EPISODE",     st.session_state.episode)
m2.metric("TOTAL REWARD",f"{st.session_state.total_reward:.0f}")
m3.metric("CRASHES 💥",  st.session_state.crashes)
m4.metric("GOALS 🏁",    st.session_state.goals)
m5.metric("LAST ACTION", st.session_state.last_action)

st.markdown("<div style='margin-top:16px'></div>", unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════════════════
# GRID RENDERER
# ══════════════════════════════════════════════════════════════════════════════

def render_grid(car_pos, path, obstacles):
    rows = []
    for r in range(GRID_H):
        cols = []
        for c in range(GRID_W):
            pos = (r, c)
            if pos == car_pos:
                cell = "🚗"
                bg = "#003322"
            elif pos == GOAL:
                cell = "🏁"
                bg = "#002244"
            elif pos == START and pos != car_pos:
                cell = "🟢"
                bg = "#001122"
            elif pos in obstacles:
                cell = "🧱"
                bg = "#221100"
            elif pos in path:
                cell = "🔵"
                bg = "#001133"
            else:
                cell = "·"
                bg = "#0d1117"

            cols.append(
                f"<td style='background:{bg}; width:48px; height:48px; "
                f"text-align:center; vertical-align:middle; font-size:1.3rem; "
                f"border:1px solid #ffffff08; border-radius:4px;'>{cell}</td>"
            )
        rows.append("<tr>" + "".join(cols) + "</tr>")

    table = (
        "<div class='game-container'>"
        "<table style='border-collapse:separate; border-spacing:3px; "
        "margin:auto; table-layout:fixed;'>"
        + "".join(rows) +
        "</table></div>"
    )
    return table


# ══════════════════════════════════════════════════════════════════════════════
# MAIN LAYOUT
# ══════════════════════════════════════════════════════════════════════════════

left, right = st.columns([3, 2])

with left:
    st.markdown("### 🗺️ GRID WORLD")
    grid_placeholder = st.empty()
    grid_placeholder.markdown(
        render_grid(
            st.session_state.car_pos,
            st.session_state.path,
            st.session_state.obstacles,
        ),
        unsafe_allow_html=True,
    )
    status_placeholder = st.empty()

with right:
    st.markdown("### 📊 TRAINING PROGRESS")
    chart_placeholder = st.empty()
    st.markdown("### 🧠 Q-TABLE SNAPSHOT")
    qtable_placeholder = st.empty()


def show_chart():
    if st.session_state.reward_history:
        chart_placeholder.line_chart(
            {"Episode Reward": st.session_state.reward_history},
            use_container_width=True,
            height=200,
        )
    else:
        chart_placeholder.info("Train the agent to see reward history.")


def show_qtable():
    Q = st.session_state.Q
    # Show Q-values for a 5x5 top-left slice
    rows_html = "<table style='width:100%; font-family:Share Tech Mono,monospace; font-size:0.65rem; border-collapse:collapse;'>"
    rows_html += "<tr><th style='color:#00f5ff; padding:4px;'>State</th>"
    for a in ACTIONS:
        rows_html += f"<th style='color:#00f5ff; padding:4px;'>{a}</th>"
    rows_html += "</tr>"
    for s in range(min(20, Q.shape[0])):
        rows_html += f"<tr><td style='color:#556688; padding:3px;'>S{s:02d}</td>"
        best = np.argmax(Q[s])
        for ai in range(N_ACTIONS):
            v = Q[s][ai]
            color = "#39ff14" if ai == best and v != 0 else "#aabbcc"
            rows_html += f"<td style='color:{color}; padding:3px;'>{v:.1f}</td>"
        rows_html += "</tr>"
    rows_html += "</table>"
    qtable_placeholder.markdown(rows_html, unsafe_allow_html=True)


show_chart()
show_qtable()

# ══════════════════════════════════════════════════════════════════════════════
# BUTTON HANDLERS
# ══════════════════════════════════════════════════════════════════════════════

if reset_btn:
    init_state()
    grid_placeholder.markdown(
        render_grid(START, [START], st.session_state.obstacles),
        unsafe_allow_html=True,
    )
    status_placeholder.markdown(
        "<div class='info-box'>🔄 Agent reset. Ready to train.</div>",
        unsafe_allow_html=True,
    )
    show_chart()
    show_qtable()

if shuffle_btn:
    sample = random.sample(OBSTACLES_POOL, min(n_obstacles, len(OBSTACLES_POOL)))
    # ensure START and GOAL are free
    sample = [o for o in sample if o not in (START, GOAL)][:n_obstacles]
    st.session_state.obstacles = sample
    st.session_state.car_pos = START
    st.session_state.path = [START]
    grid_placeholder.markdown(
        render_grid(START, [START], st.session_state.obstacles),
        unsafe_allow_html=True,
    )
    status_placeholder.markdown(
        "<div class='info-box'>🎲 New map generated! Re-train the agent.</div>",
        unsafe_allow_html=True,
    )
    st.session_state.trained = False

# ── TRAIN ─────────────────────────────────────────────────────────────────────
if train_btn:
    obstacles = set(st.session_state.obstacles)
    Q = st.session_state.Q
    reward_history = []
    progress_bar = st.progress(0, text="Training agent…")

    for ep in range(n_episodes):
        pos = START
        ep_reward = 0
        done = False
        steps = 0

        while not done and steps < 200:
            state = get_state(pos)
            action_idx = choose_action(Q, state, epsilon)
            action = ACTIONS[action_idx]
            new_pos, reward, done = step(pos, action, obstacles)
            next_state = get_state(new_pos)
            update_q(Q, state, action_idx, reward, next_state, alpha, gamma)
            pos = new_pos
            ep_reward += reward
            steps += 1

        reward_history.append(ep_reward)
        if ep % max(1, n_episodes // 20) == 0:
            progress_bar.progress((ep + 1) / n_episodes, text=f"Episode {ep+1}/{n_episodes}  Reward: {ep_reward:.0f}")

    progress_bar.empty()
    st.session_state.Q = Q
    st.session_state.episode = n_episodes
    st.session_state.reward_history = reward_history
    st.session_state.trained = True
    st.session_state.car_pos = START
    st.session_state.path = [START]

    show_chart()
    show_qtable()
    status_placeholder.markdown(
        f"<div class='info-box success-box'>✅ Training complete! {n_episodes} episodes. Final reward: {reward_history[-1]:.0f}</div>",
        unsafe_allow_html=True,
    )

# ── RUN CAR ───────────────────────────────────────────────────────────────────
if run_btn:
    if not st.session_state.trained:
        status_placeholder.markdown(
            "<div class='info-box crash-box'>⚠️ Please train the agent first!</div>",
            unsafe_allow_html=True,
        )
    else:
        obstacles = set(st.session_state.obstacles)
        Q = st.session_state.Q
        pos = START
        path = [START]
        done = False
        steps = 0
        ep_reward = 0

        while not done and steps < 200:
            state = get_state(pos)
            action_idx = int(np.argmax(Q[state]))
            action = ACTIONS[action_idx]
            new_pos, reward, done = step(pos, action, obstacles)
            ep_reward += reward
            steps += 1

            if reward == -10:
                # Crashed — show crash, pause, restart
                st.session_state.crashes += 1
                grid_placeholder.markdown(
                    render_grid(pos, path, obstacles),
                    unsafe_allow_html=True,
                )
                status_placeholder.markdown(
                    f"<div class='info-box crash-box'>💥 CRASH! Hit obstacle at {pos}. Restarting…</div>",
                    unsafe_allow_html=True,
                )
                time.sleep(0.8)
                pos = START
                path = [START]
                done = False
                steps = 0
                ep_reward = 0
                continue

            pos = new_pos
            path.append(pos)

            grid_placeholder.markdown(
                render_grid(pos, path, obstacles),
                unsafe_allow_html=True,
            )
            status_placeholder.markdown(
                f"<div class='info-box'>🚗 Step {steps} | Action: <b>{action}</b> | Reward: {reward}</div>",
                unsafe_allow_html=True,
            )
            time.sleep(0.18)

        if pos == GOAL:
            st.session_state.goals += 1
            st.session_state.total_reward += ep_reward
            st.session_state.car_pos = pos
            st.session_state.path = path
            st.session_state.last_action = action
            grid_placeholder.markdown(
                render_grid(pos, path, obstacles),
                unsafe_allow_html=True,
            )
            status_placeholder.markdown(
                f"<div class='info-box success-box'>🏁 GOAL REACHED! Steps: {steps} | Total reward: {ep_reward:.0f}</div>",
                unsafe_allow_html=True,
            )
        elif steps >= 200:
            status_placeholder.markdown(
                "<div class='info-box crash-box'>⚠️ Max steps reached. Try more training episodes.</div>",
                unsafe_allow_html=True,
            )

        show_qtable()
