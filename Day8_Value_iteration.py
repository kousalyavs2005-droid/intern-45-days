"""
Value Iteration on a small Grid World (Markov Decision Process)
================================================================

THE MDP  (S, A, P, R, gamma)
----------------------------
States  S : every free cell of a 3x4 grid. (1,1) is a wall. Two cells are terminal:
            (0,3) = goal (+1), (1,3) = pit (-1).
Actions A : Up, Down, Left, Right.
P(s'|s,a) : the floor is slippery. The agent moves in the intended direction
            with prob 0.8, and slips to each perpendicular side with prob 0.1.
            Bumping into a wall or the edge means it stays where it is.
Rewards R : -0.04 for every step (a "living cost" that pushes the agent to finish),
            +1 on reaching the goal, -1 on falling into the pit.
gamma     : discount factor 0.9 - future rewards are worth a bit less than immediate ones.

VALUE ITERATION
---------------
V(s) = how much total discounted reward you can expect starting from s
       if you act optimally from there on.

Repeat the Bellman optimality update until values stop changing:
    V(s) <- max_a  sum_{s'} P(s'|s,a) * [ R(s') + gamma * V(s') ]

POLICY
------
Once V has converged, the optimal policy just picks the best action in each state:
    pi(s) = argmax_a  sum_{s'} P(s'|s,a) * [ R(s') + gamma * V(s') ]
"""

import numpy as np
import matplotlib.pyplot as plt

# ---------------- Grid world definition ----------------
ROWS, COLS = 3, 4
WALLS = {(1, 1)}
TERMINALS = {(0, 3): 1.0, (1, 3): -1.0}
STEP_REWARD = -0.04
GAMMA = 0.9
THETA = 1e-6          # convergence threshold

ACTIONS = {"U": (-1, 0), "D": (1, 0), "L": (0, -1), "R": (0, 1)}
ARROWS = {"U": "↑", "D": "↓", "L": "←", "R": "→"}
PERPENDICULAR = {"U": ("L", "R"), "D": ("L", "R"), "L": ("U", "D"), "R": ("U", "D")}

STATES = [(r, c) for r in range(ROWS) for c in range(COLS) if (r, c) not in WALLS]


def move(state, action):
    """Deterministic result of one move; stays put if blocked."""
    dr, dc = ACTIONS[action]
    r, c = state[0] + dr, state[1] + dc
    if 0 <= r < ROWS and 0 <= c < COLS and (r, c) not in WALLS:
        return (r, c)
    return state


def transitions(state, action):
    """List of (probability, next_state) for the slippery floor."""
    side1, side2 = PERPENDICULAR[action]
    return [(0.8, move(state, action)),
            (0.1, move(state, side1)),
            (0.1, move(state, side2))]


def reward(next_state):
    """Reward received on entering next_state."""
    return TERMINALS.get(next_state, STEP_REWARD)


def q_value(state, action, V):
    """Expected return of taking `action` in `state`, then following V."""
    return sum(p * (reward(s2) + GAMMA * V[s2]) for p, s2 in transitions(state, action))


# ---------------- Value iteration ----------------
def value_iteration():
    V = {s: 0.0 for s in STATES}          # terminals stay 0: the episode ends there
    history = []
    iteration = 0
    while True:
        delta = 0.0
        new_V = V.copy()
        for s in STATES:
            if s in TERMINALS:
                continue
            new_V[s] = max(q_value(s, a, V) for a in ACTIONS)
            delta = max(delta, abs(new_V[s] - V[s]))
        V = new_V
        iteration += 1
        history.append(delta)
        if delta < THETA:
            break
    return V, iteration, history


def extract_policy(V):
    return {s: max(ACTIONS, key=lambda a: q_value(s, a, V))
            for s in STATES if s not in TERMINALS}


# ---------------- Pretty printing ----------------
def print_values(V):
    print("\nState values V(s):")
    for r in range(ROWS):
        row = []
        for c in range(COLS):
            if (r, c) in WALLS:
                row.append(" WALL ")
            elif (r, c) in TERMINALS:
                row.append(f"{TERMINALS[(r, c)]:+.2f} ")
            else:
                row.append(f"{V[(r, c)]:+.3f}")
        print("  ".join(row))


def print_policy(policy):
    print("\nOptimal policy pi(s):")
    for r in range(ROWS):
        row = []
        for c in range(COLS):
            if (r, c) in WALLS:
                row.append("#")
            elif (r, c) in TERMINALS:
                row.append("G" if TERMINALS[(r, c)] > 0 else "P")
            else:
                row.append(ARROWS[policy[(r, c)]])
        print("  ".join(row))


def plot(V, policy, history, path="day8_value_iteration.png"):
    grid = np.full((ROWS, COLS), np.nan)
    for s in STATES:
        grid[s] = TERMINALS.get(s, V[s])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
    im = ax1.imshow(grid, cmap="RdYlGn", vmin=-1, vmax=1)
    for r in range(ROWS):
        for c in range(COLS):
            if (r, c) in WALLS:
                ax1.text(c, r, "WALL", ha="center", va="center", fontsize=9)
            elif (r, c) in TERMINALS:
                ax1.text(c, r, f"{TERMINALS[(r, c)]:+.0f}", ha="center", va="center",
                         fontsize=14, weight="bold")
            else:
                ax1.text(c, r, f"{ARROWS[policy[(r, c)]]}\n{V[(r, c)]:.2f}",
                         ha="center", va="center", fontsize=11)
    ax1.set_title("Values and optimal policy")
    ax1.set_xticks(range(COLS))
    ax1.set_yticks(range(ROWS))
    fig.colorbar(im, ax=ax1, fraction=0.046)

    ax2.plot(history, marker=".")
    ax2.set_yscale("log")
    ax2.set_xlabel("Iteration")
    ax2.set_ylabel("Max value change (delta)")
    ax2.set_title("Convergence")
    ax2.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(path, dpi=120)
    print(f"\nPlot saved to {path}")


if __name__ == "__main__":
    V, iterations, history = value_iteration()
    print(f"Value iteration converged in {iterations} iterations (gamma={GAMMA}, theta={THETA})")
    print_values(V)
    policy = extract_policy(V)
    print_policy(policy)
    plot(V, policy, history)