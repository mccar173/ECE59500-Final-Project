import random
import time
from collections import defaultdict

import matplotlib.pyplot as plt


COLORS = ("R", "G", "B", "Y")


class Uno:
    def __init__(self):
        self.num_players = 3
        self.reset()

    def reset(self):
        self.deck = [(color, rank) for color in COLORS for rank in range(10)] * 2
        random.shuffle(self.deck)
        self.hands = [
            [self.deck.pop() for _ in range(6)]
            for _ in range(self.num_players)
        ]
        self.top = self.deck.pop()
        self.player = 0

    def legal_actions(self, player):
        playable = sorted({
            card for card in self.hands[player]
            if card[0] == self.top[0] or card[1] == self.top[1]
        })
        return playable or ["DRAW"]

    def step(self, action):
        player = self.player
        if action == "DRAW":
            if self.deck:
                self.hands[player].append(self.deck.pop())
        else:
            self.hands[player].remove(action)
            self.top = action

        if not self.hands[player]:
            return True, player

        self.player = (player + 1) % self.num_players
        return False, None


class MonteCarloAgent:
    def __init__(self, epsilon=0.1, gamma=0.9):
        self.Q = defaultdict(float)
        self.N = defaultdict(int)
        self.epsilon = epsilon
        self.gamma = gamma

    def choose_action(self, state, actions):
        if random.random() < self.epsilon:
            return random.choice(actions)

        best_value = max(self.Q[(state, action)] for action in actions)
        best_actions = [
            action for action in actions if self.Q[(state, action)] == best_value
        ]
        return random.choice(best_actions)

    def update(self, episode, final_reward):
        discounted_return = final_reward
        returns = []
        for state, action in reversed(episode):
            returns.append(((state, action), discounted_return))
            discounted_return *= self.gamma

        visited = set()
        total_change = 0.0
        for key, discounted_return in reversed(returns):
            if key in visited:
                continue
            visited.add(key)

            old_q = self.Q[key]
            self.N[key] += 1
            self.Q[key] += (discounted_return - old_q) / self.N[key]
            total_change += abs(self.Q[key] - old_q)

        return total_change / len(visited) if visited else 0.0


def get_state(game):
    return (
        tuple(sorted(game.hands[0])),
        game.top,
        tuple(len(hand) for hand in game.hands[1:]),
    )


def play_game(game, agent, max_turns=200):
    game.reset()
    episode = []

    for _ in range(max_turns):
        player = game.player
        actions = game.legal_actions(player)
        if player == 0:
            state = get_state(game)
            action = agent.choose_action(state, actions)
            episode.append((state, action))
        else:
            action = random.choice(actions)

        done, winner = game.step(action)
        if done:
            reward = 1 if winner == 0 else -1
            return winner, agent.update(episode, reward)

    return None, 0.0


def main():
    num_games = 30_000
    window = 500
    tolerance = 0.02
    patience = 5

    game = Uno()
    agent = MonteCarloAgent(epsilon=0.1, gamma=0.9)
    wins = [0] * game.num_players
    draws = 0
    window_wins = 0
    window_q_change = 0.0
    game_counts, win_rates, q_changes = [], [], []
    convergence_game = None
    stable_count = 0

    start_time = time.perf_counter()
    print("Training a Monte Carlo UNO agent against two random opponents.")

    for game_number in range(1, num_games + 1):
        winner, q_change = play_game(game, agent)
        if winner is None:
            draws += 1
        else:
            wins[winner] += 1

        window_wins += int(winner == 0)
        window_q_change += q_change

        if game_number % window != 0:
            continue

        win_rates.append(window_wins / window)
        q_changes.append(window_q_change / window)
        game_counts.append(game_number)
        window_wins = 0
        window_q_change = 0.0

        if len(win_rates) >= 2:
            difference = abs(win_rates[-1] - win_rates[-2])
            stable_count = stable_count + 1 if difference < tolerance else 0
            if convergence_game is None and stable_count >= patience:
                convergence_game = game_number

        print(
            f"Game {game_number:,} | Player 1 win rate = {win_rates[-1]:.1%} | "
            f"Average absolute Q change = {q_changes[-1]:.6f}"
        )

    elapsed_time = time.perf_counter() - start_time
    print(f"\nTotal games: {num_games:,}")
    for player, win_count in enumerate(wins, start=1):
        print(f"Player {player} wins: {win_count:,} ({win_count / num_games:.2%})")
    print(f"Draws: {draws:,}")
    average_reward = (wins[0] - sum(wins[1:])) / num_games
    print(f"Player 1 average reward per game: {average_reward:+.4f}")
    print(f"Training time: {elapsed_time:.2f} seconds")
    print(f"Training speed: {num_games / elapsed_time:,.2f} games/second")
    if convergence_game is None:
        print("Win-rate convergence criterion was not met.")
    else:
        print(f"Win-rate convergence criterion first met at game {convergence_game:,}.")
    print(f"Learned state-action pairs: {len(agent.N):,}")

    fig, axes = plt.subplots(2, 1, figsize=(10, 8), sharex=True)
    axes[0].plot(game_counts, win_rates, label="Player 1 win rate")
    if convergence_game is not None:
        axes[0].axvline(convergence_game, linestyle="--", color="red",
                        label=f"Criterion met at game {convergence_game:,}")
    axes[0].set_ylabel("Win rate")

    axes[1].plot(game_counts, q_changes, label="Average absolute Q-value change")
    axes[1].set_xlabel("Training games")
    axes[1].set_ylabel("Average absolute Q change")
    for ax in axes:
        ax.legend()
        ax.grid(True)
    fig.suptitle("Three-player Monte Carlo UNO")
    fig.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
