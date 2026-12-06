
import random
import time
from collections import defaultdict

import numpy as np
import matplotlib.pyplot as plt
import rlcard


# -----------------------------------------
# Monte Carlo Agent
# -----------------------------------------

class MonteCarloAgent:

    def __init__(self, epsilon=0.1, gamma=0.9):
        self.Q = defaultdict(float)
        self.N = defaultdict(int)
        self.epsilon = epsilon
        self.gamma = gamma

    def choose_action(self, state, actions):

        # Epsilon-greedy action selection
        if random.random() < self.epsilon:
            return random.choice(actions)

        best_value = max(
            self.Q[(state, action)]
            for action in actions
        )

        best_actions = [
            action for action in actions
            if self.Q[(state, action)] == best_value
        ]

        return random.choice(best_actions)

    def update(self, episode, final_reward):

        G = final_reward
        returns = []

        # Calculate discounted returns
        for state, action in reversed(episode):
            returns.append(((state, action), G))
            G *= self.gamma

        visited = set()
        total_change = 0.0

        # First-visit Monte Carlo updates
        for key, G in reversed(returns):

            if key in visited:
                continue

            visited.add(key)

            old_q = self.Q[key]

            self.N[key] += 1

            self.Q[key] += (
                G - self.Q[key]
            ) / self.N[key]

            total_change += abs(
                self.Q[key] - old_q
            )

        return (
            total_change / len(visited)
            if visited else 0.0
        )


# -----------------------------------------
# State Representation
# -----------------------------------------

def get_state(state):

    # Convert RLCard observation into
    # a hashable tuple.

    return tuple(
        np.asarray(state['obs']).flatten().tolist()
    )


# -----------------------------------------
# Create Three-Player UNO Environment
# -----------------------------------------

def create_environment():

    env = rlcard.make('uno')

    # Configure the underlying UNO game
    # for three players.

    env.game.configure({
        'game_num_players': 3
    })

    # Update environment player information
    env.num_players = 3

    env.state_shape = [
        [4, 4, 15] for _ in range(3)
    ]

    env.action_shape = [
        None for _ in range(3)
    ]

    return env


# -----------------------------------------
# Play One Game
# -----------------------------------------

def play_game(env, agent, max_turns=1000):

    state, player = env.reset()

    episode = []

    for _ in range(max_turns):

        if env.is_over():
            break

        # Get current player's observation
        state = env.get_state(player)

        # Get legal action IDs
        legal_actions = list(
            state['legal_actions'].keys()
        )

        if player == 0:

            # Monte Carlo learning agent
            encoded_state = get_state(state)

            action = agent.choose_action(
                encoded_state,
                legal_actions
            )

            episode.append((
                encoded_state,
                action
            ))

        else:

            # Players 2 and 3 use random policies
            action = random.choice(legal_actions)

        # Execute action
        state, player = env.step(action)

    # Check whether the game completed
    if not env.is_over():
        return None, 0.0

    # Get the winner directly from RLCard's game
    winner = env.game.round.winner

    if winner is None or len(winner) != 1:
        return None, 0.0

    winner = winner[0]

    # Correct three-player rewards
    rewards = [-1, -1, -1]
    rewards[winner] = 1

    # Update Player 1's Monte Carlo agent
    q_change = agent.update(
        episode,
        rewards[0]
    )

    return winner, q_change


# -----------------------------------------
# Main Training Function
# -----------------------------------------

def main():

    num_games = 30_000
    window = 500

    tolerance = 0.02
    patience = 5

    env = create_environment()

    agent = MonteCarloAgent(
        epsilon=0.1,
        gamma=0.9
    )

    wins = [0, 0, 0]
    draws = 0

    window_wins = 0
    window_q_change = 0.0

    game_counts = []
    win_rates = []
    q_changes = []

    convergence_game = None
    stable_count = 0

    start_time = time.perf_counter()

    print(
        "Training Monte Carlo UNO Agent "
        "against two random opponents."
    )

    print(f"Number of players: {env.num_players}")
    print(f"Number of actions: {env.num_actions}")

    for game_number in range(1, num_games + 1):

        winner, q_change = play_game(
            env,
            agent
        )

        if winner is None:
            draws += 1
        else:
            wins[winner] += 1

        # Track Player 1 wins
        window_wins += int(winner == 0)

        window_q_change += q_change

        if game_number % window != 0:
            continue

        # Calculate moving averages
        recent_win_rate = window_wins / window

        recent_q_change = (
            window_q_change / window
        )

        win_rates.append(recent_win_rate)
        q_changes.append(recent_q_change)
        game_counts.append(game_number)

        window_wins = 0
        window_q_change = 0.0

        # Check convergence using win rate
        if len(win_rates) >= 2:

            difference = abs(
                win_rates[-1] - win_rates[-2]
            )

            if difference < tolerance:
                stable_count += 1
            else:
                stable_count = 0

            if (
                convergence_game is None
                and stable_count >= patience
            ):
                convergence_game = game_number

        print(
            f"Game {game_number:,} | "
            f"Player 1 Win Rate = {recent_win_rate:.1%} | "
            f"Average Q Change = {recent_q_change:.6f}"
        )

    # -------------------------------------
    # Training Results
    # -------------------------------------

    elapsed_time = (
        time.perf_counter() - start_time
    )

    completed_games = sum(wins)

    print("\nTraining Complete!")

    print(f"Total Games: {num_games:,}")
    print(f"Completed Games: {completed_games:,}")

    for player, win_count in enumerate(wins, start=1):

        print(
            f"Player {player} Wins: "
            f"{win_count:,} "
            f"({win_count / num_games:.2%})"
        )

    print(f"Draws: {draws:,}")

    # Player 1 receives +1 for winning
    # and -1 for losing to either opponent.
    average_reward = (
        wins[0] - wins[1] - wins[2]
    ) / num_games

    print(
        f"Player 1 Average Reward per Game: "
        f"{average_reward:+.4f}"
    )

    print(
        f"Training Time: {elapsed_time:.2f} seconds"
    )

    print(
        f"Training Speed: "
        f"{num_games / elapsed_time:,.2f} games/second"
    )

    if convergence_game is None:

        print(
            "Win-rate convergence criterion was not met."
        )

    else:

        print(
            f"Convergence Game: {convergence_game:,}"
        )

    print(
        f"Learned State-Action Pairs: "
        f"{len(agent.N):,}"
    )

    # -------------------------------------
    # Plot Convergence
    # -------------------------------------

    fig, axes = plt.subplots(
        2, 1,
        figsize=(10, 8),
        sharex=True
    )

    # Win rate
    axes[0].plot(
        game_counts,
        win_rates,
        label="Player 1 Win Rate"
    )

    if convergence_game is not None:

        axes[0].axvline(
            convergence_game,
            linestyle="--",
            color="red",
            label="Convergence"
        )

    axes[0].set_ylabel("Win Rate")

    axes[0].set_title(
        "Three-Player Monte Carlo UNO Win Rate"
    )

    # Q-value changes
    axes[1].plot(
        game_counts,
        q_changes,
        label="Average Absolute Q-value Change"
    )

    axes[1].set_xlabel("Training Games")
    axes[1].set_ylabel("Average Absolute Q Change")

    axes[1].set_title(
        "Monte Carlo Q-value Convergence"
    )

    for ax in axes:
        ax.legend()
        ax.grid(True)

    fig.suptitle(
        "Three-Player Monte Carlo UNO (RLCard)"
    )

    fig.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
