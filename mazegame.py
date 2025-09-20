# maze_game.py
import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
from collections import deque
import random, time, os
import pandas as pd

st.set_page_config(page_title="Maze Game", layout="centered")

LEADERBOARD_FILE = "leaderboard.csv"

# ---------- Maze generation ----------
def make_empty_grid(h, w):
    return np.ones((h, w), dtype=np.uint8)

def carve_maze(grid, start):
    h, w = grid.shape
    stack = [start]
    grid[start] = 0
    while stack:
        (r, c) = stack[-1]
        neighbors = []
        for dr, dc in [(-2,0),(2,0),(0,-2),(0,2)]:
            nr, nc = r+dr, c+dc
            if 0 < nr < h and 0 < nc < w and grid[nr, nc] == 1:
                neighbors.append((nr, nc))
        if neighbors:
            nr, nc = random.choice(neighbors)
            wall_r, wall_c = (r + nr)//2, (c + nc)//2
            grid[wall_r, wall_c] = 0
            grid[nr, nc] = 0
            stack.append((nr, nc))
        else:
            stack.pop()
    return grid

def generate_maze(rows, cols, seed=None):
    if seed is not None:
        random.seed(seed)
        np.random.seed(seed)
    h = rows*2 + 1
    w = cols*2 + 1
    grid = make_empty_grid(h, w)
    start = (1,1)
    grid[start] = 0
    grid = carve_maze(grid, start)
    return grid

# ---------- Utilities ----------
def find_random_open_cell(grid, prefer=(1,1)):
    h,w = grid.shape
    if prefer and 0 <= prefer[0] < h and 0 <= prefer[1] < w and grid[prefer] == 0:
        return prefer
    open_cells = list(zip(*np.where(grid == 0)))
    return random.choice(open_cells)

def neighbors4(pos, grid):
    r,c = pos
    h,w = grid.shape
    for dr,dc in [(-1,0),(1,0),(0,-1),(0,1)]:
        nr, nc = r+dr, c+dc
        if 0 <= nr < h and 0 <= nc < w and grid[nr,nc] == 0:
            yield (nr,nc)

def bfs_shortest_path(grid, start, goal):
    if start == goal: return [start]
    q = deque([start])
    parent = {start: None}
    while q:
        node = q.popleft()
        for nb in neighbors4(node, grid):
            if nb not in parent:
                parent[nb] = node
                if nb == goal:
                    path = [goal]
                    cur = goal
                    while parent[cur] is not None:
                        cur = parent[cur]
                        path.append(cur)
                    return path[::-1]
                q.append(nb)
    return None

# ---------- Leaderboard persistence ----------
def load_leaderboard():
    if os.path.exists(LEADERBOARD_FILE):
        return pd.read_csv(LEADERBOARD_FILE)
    return pd.DataFrame(columns=["name", "time", "steps"])

def save_leaderboard(df):
    df.to_csv(LEADERBOARD_FILE, index=False)

def add_to_leaderboard(name, duration, steps):
    df = load_leaderboard()
    df = pd.concat([df, pd.DataFrame([{"name": name, "time": duration, "steps": steps}])], ignore_index=True)
    df = df.sort_values("time").head(5)  # keep top 5
    save_leaderboard(df)
    return df

# ---------- State init ----------
def init_state(rows, cols, seed=None):
    maze = generate_maze(rows, cols, seed)
    h,w = maze.shape
    start = find_random_open_cell(maze, (1,1))
    goal = find_random_open_cell(maze, (h-2, w-2))
    st.session_state.maze = maze
    st.session_state.player = start
    st.session_state.goal = goal
    st.session_state.steps = 0
    st.session_state.solved_path = None
    st.session_state.won = False
    st.session_state.footsteps = [start]   # path walked
    st.session_state.start_time = time.time()
    st.session_state.end_time = None

def move_player(dr, dc):
    if st.session_state.won: return
    r,c = st.session_state.player
    nr, nc = r+dr, c+dc
    maze = st.session_state.maze
    if 0 <= nr < maze.shape[0] and 0 <= nc < maze.shape[1] and maze[nr,nc] == 0:
        st.session_state.player = (nr,nc)
        st.session_state.steps += 1
        st.session_state.footsteps.append((nr,nc))
        if st.session_state.player == st.session_state.goal:
            st.session_state.won = True
            st.session_state.end_time = time.time()
            duration = round(st.session_state.end_time - st.session_state.start_time, 2)
            name = st.session_state.get("player_name", "Anonymous")
            st.session_state.leaderboard = add_to_leaderboard(name, duration, st.session_state.steps)

# ---------- UI ----------
st.title("🧩 Maze Game — Footsteps, Timer & Leaderboard with Player Names")

# Player name
st.session_state.player_name = st.text_input("Enter your name:", st.session_state.get("player_name", ""))

col1, col2 = st.columns([2,1])
with col1:
    rows = st.number_input("Rows (cells)", min_value=5, max_value=40, value=10)
    cols = st.number_input("Cols (cells)", min_value=5, max_value=40, value=15)
    if 'maze' not in st.session_state or st.button("New Maze (reset)"):
        init_state(rows, cols)

    st.markdown("**Move**")
    r1, r2, r3 = st.columns([1,1,1])
    with r1:
        if st.button("⬆️"):
            move_player(-1,0)
    with r2:
        if st.button("⬅️"):
            move_player(0,-1)
        if st.button("➡️"):
            move_player(0,1)
    with r3:
        if st.button("⬇️"):
            move_player(1,0)

    if st.button("Solve (show shortest path)"):
        path = bfs_shortest_path(st.session_state.maze, st.session_state.player, st.session_state.goal)
        st.session_state.solved_path = path

    st.markdown(f"**Steps:** {st.session_state.get('steps',0)}")
    if st.session_state.get("won", False):
        duration = round(st.session_state.end_time - st.session_state.start_time, 2)
        st.success(f"🎉 {st.session_state.player_name} reached the goal in {st.session_state.steps} steps and {duration} seconds!")
    else:
        elapsed = round(time.time() - st.session_state.start_time, 1)
        st.info(f"⏱ Time elapsed: {elapsed} sec")

with col2:
    st.markdown("### Leaderboard (Top 5)")
    if "leaderboard" not in st.session_state:
        st.session_state.leaderboard = load_leaderboard()
    if not st.session_state.leaderboard.empty:
        for i, rec in st.session_state.leaderboard.iterrows():
            st.write(f"{i+1}. {rec['name']} — ⏱ {rec['time']} sec, {int(rec['steps'])} steps")
    else:
        st.write("No scores yet!")

# ---------- Drawing ----------
def draw_maze(grid, player, goal, footsteps=None, solved_path=None):
    h,w = grid.shape
    img = np.zeros((h, w, 3), dtype=float)
    img[grid==0] = [1,1,1]  # path = white
    gr, gc = goal; img[gr,gc] = [0.3,1,0.3]
    pr, pc = player; img[pr,pc] = [0.3,0.5,1]
    if footsteps:
        for (r,c) in footsteps:
            if (r,c) not in [player, goal]:
                img[r,c] = [1,0.8,0.3]  # footsteps = orange
    if solved_path:
        for (r,c) in solved_path:
            if (r,c) not in [player, goal]:
                img[r,c] = [1,1,0.4]  # solved path = yellow
    fig, ax = plt.subplots(figsize=(6, 6 * (h/w)))
    ax.imshow(img, interpolation='nearest')
    ax.axis('off')
    return fig

maze = st.session_state.get('maze')
player = st.session_state.get('player')
goal = st.session_state.get('goal')
footsteps = st.session_state.get('footsteps')
solved_path = st.session_state.get('solved_path')

if maze is not None:
    fig = draw_maze(maze, player, goal, footsteps, solved_path)
    st.pyplot(fig)
else:
    st.info("Click 'New Maze (reset)' to start!")
