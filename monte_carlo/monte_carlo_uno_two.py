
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

        # Epsilon-greedy policy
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
            returns.append((state, action, G))
            G *= self.gamma

        visited = set()
        q_changes = []

        # First-visit Monte Carlo updates
        for state, action, G in reversed(returns):

            key = (state, action)

            if key in visited:
                continue

            visited.add(key)

            old_q = self.Q[key]

            self.N[key] += 1

            self.Q[key] += (
                G - self.Q[key]
            ) / self.N[key]

            q_changes.append(
                abs(self.Q[key] - old_q)
            )

        return (
            sum(q_changes) / len(q_changes)
            if q_changes else 0
        )


# -----------------------------------------
# State Representation
# -----------------------------------------

def get_state(state):

    # Convert RLCard observation into
    # a hashable tuple for the Q-table.

    return tuple(
        np.asarray(state['obs']).flatten().tolist()
    )


# -----------------------------------------
# Play One UNO Game
# -----------------------------------------

def play_game(env, agent, max_turns=1000):

    state, player = env.reset()

    episode = []

    for _ in range(max_turns):

        if env.is_over():
            break

        # Get the current player's state
        current_state = env.get_state(player)

        # Legal actions are integer action IDs
        legal_actions = list(
            current_state['legal_actions'].keys()
        )

        if player == 0:

            # RL agent
            encoded_state = get_state(current_state)

            action = agent.choose_action(
                encoded_state,
                legal_actions
            )

            episode.append((
                encoded_state,
                action
            ))

        else:

            # Random opponent
            action = random.choice(legal_actions)

        # Execute action in RLCard
        state, player = env.step(action)

    # Check whether the game completed
    if not env.is_over():
        return None, 0, None

    # Get final rewards
    rewards = env.get_payoffs()

    final_reward = float(rewards[0])

    # Update Monte Carlo agent
    q_change = agent.update(
        episode,
        final_reward
    )

    winner = 0 if final_reward > 0 else 1

    return winner, q_change, final_reward


# -----------------------------------------
# Main Training Function
# -----------------------------------------

def main():

    num_games = 30000
    window = 500

    tolerance = 0.02
    patience = 5

    # Create RLCard UNO environment
    env = rlcard.make('uno')

    agent = MonteCarloAgent(
        epsilon=0.1,
        gamma=0.9
    )

    player1_wins = 0
    player2_wins = 0
    draws = 0

    win_history = []
    q_change_history = []
    reward_history = []

    win_rates = []
    q_changes = []
    average_rewards = []
    episodes = []

    convergence_episode = None
    stable_count = 0

    # Overall reward tracking
    total_reward = 0.0
    completed_games = 0

    start_time = time.perf_counter()

    print("Training Monte Carlo UNO Agent using RLCard.")

    for i in range(num_games):

        winner, q_change, reward = play_game(
            env,
            agent
        )

        if winner == 0:

            player1_wins += 1
            win_history.append(1)

        elif winner == 1:

            player2_wins += 1
            win_history.append(0)

        else:

            draws += 1
            win_history.append(0)

        q_change_history.append(q_change)

        # Only count completed games in reward average
        if reward is not None:

            reward_history.append(reward)

            total_reward += reward
            completed_games += 1

        # Calculate convergence every 500 games
        if (i + 1) % window == 0:

            recent_win_rate = np.mean(
                win_history[-window:]
            )

            recent_q_change = np.mean(
                q_change_history[-window:]
            )

            # Average reward over the last 500 attempted games
            recent_rewards = reward_history[-window:]

            recent_average_reward = (
                np.mean(recent_rewards)
                if recent_rewards else 0.0
            )

            win_rates.append(recent_win_rate)
            q_changes.append(recent_q_change)
            average_rewards.append(recent_average_reward)

            episodes.append(i + 1)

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
                    stable_count >= patience
                    and convergence_episode is None
                ):

                    convergence_episode = i + 1

            print(
                f"Episode {i + 1}: "
                f"Win Rate = {recent_win_rate:.3f}, "
                f"Average Reward = {recent_average_reward:.4f}, "
                f"Q Change = {recent_q_change:.6f}"
            )

    elapsed_time = (
        time.perf_counter() - start_time
    )

    # -------------------------------------
    # Training Results
    # -------------------------------------

    print("\nTraining Complete!")

    print(f"Total Games Attempted: {num_games}")
    print(f"Completed Games: {completed_games}")

    print(f"Player 1 Wins: {player1_wins}")
    print(f"Player 2 Wins: {player2_wins}")
    print(f"Draws/Truncated Games: {draws}")

    if completed_games > 0:

        print(
            f"Player 1 Win Rate: "
            f"{player1_wins / completed_games:.2%}"
        )

        # Final average reward
        final_average_reward = (
            total_reward / completed_games
        )

        print(
            f"Final Average Reward: "
            f"{final_average_reward:.4f}"
        )

    else:

        final_average_reward = 0.0

        print("No completed games to calculate average reward.")

    print(
        f"Training Time: {elapsed_time:.2f} seconds"
    )

    print(
        f"Training Speed: "
        f"{num_games / elapsed_time:.2f} games/second"
    )

    if convergence_episode is not None:

        print(
            f"Convergence Episode: "
            f"{convergence_episode}"
        )

    else:

        print("Convergence not detected.")

    print(
        f"Learned State-Action Pairs: "
        f"{len(agent.Q)}"
    )

    # -------------------------------------
    # Plot Convergence
    # -------------------------------------

    fig, axes = plt.subplots(
        3, 1,
        figsize=(10, 12)
    )

    # Win rate convergence
    axes[0].plot(
        episodes,
        win_rates,
        label="Win Rate"
    )

    if convergence_episode is not None:

        axes[0].axvline(
            convergence_episode,
            linestyle="--",
            color="red",
            label="Convergence"
        )

    axes[0].set_xlabel("Training Episodes")
    axes[0].set_ylabel("Win Rate")

    axes[0].set_title(
        "Monte Carlo UNO Win Rate Convergence (RLCard)"
    )

    axes[0].legend()
    axes[0].grid(True)

    # Q-value convergence
    axes[1].plot(
        episodes,
        q_changes,
        label="Average Q-value Change"
    )

    axes[1].set_xlabel("Training Episodes")
    axes[1].set_ylabel("Average Absolute Q Change")

    axes[1].set_title(
        "Monte Carlo Q-value Convergence (RLCard)"
    )

    axes[1].legend()
    axes[1].grid(True)

    # Average reward convergence
    axes[2].plot(
        episodes,
        average_rewards,
        label="Average Reward",
        marker="o",
        markersize=3
    )

    axes[2].axhline(
        0,
        linestyle="--",
        alpha=0.5
    )

    axes[2].set_xlabel("Training Episodes")
    axes[2].set_ylabel("Average Reward")

    axes[2].set_title(
        "Monte Carlo UNO Average Reward Convergence (RLCard)"
    )

    axes[2].legend()
    axes[2].grid(True)

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
