import argparse
import math
import random
import time
from collections import defaultdict
from itertools import combinations
import matplotlib.pyplot as plt
import numpy as np

RANKS = range(2, 15)
DECK = [(r, s) for r in RANKS for s in range(4)]
STREETS = ('preflop', 'flop', 'turn', 'river')


def score_five(cards):
    ranks = sorted((r for r, _ in cards), reverse=True)
    counts = {r: ranks.count(r) for r in set(ranks)}
    groups = sorted(((n, r) for r, n in counts.items()), reverse=True)
    flush = len({s for _, s in cards}) == 1
    unique = sorted(set(ranks), reverse=True)
    if 14 in unique:
        unique.append(1)
    straight = next((unique[i] for i in range(len(unique) - 4)
                     if unique[i] - unique[i + 4] == 4), 0)
    if flush and straight:
        return (8, straight)
    if groups[0][0] == 4:
        return (7, groups[0][1], groups[1][1])
    if groups[0][0] == 3 and groups[1][0] == 2:
        return (6, groups[0][1], groups[1][1])
    if flush:
        return (5, *ranks)
    if straight:
        return (4, straight)
    if groups[0][0] == 3:
        return (3, groups[0][1], *sorted((r for r in ranks if r != groups[0][1]), reverse=True))
    if groups[0][0] == 2 and groups[1][0] == 2:
        pairs = sorted((groups[0][1], groups[1][1]), reverse=True)
        return (2, *pairs, max(r for r in ranks if r not in pairs))
    if groups[0][0] == 2:
        return (1, groups[0][1], *sorted((r for r in ranks if r != groups[0][1]), reverse=True))
    return (0, *ranks)


def score_seven(cards):
    return max(score_five(c) for c in combinations(cards, 5))


def hand_bucket(hole, board):
    if len(board) < 3:
        a, b = sorted((c[0] for c in hole), reverse=True)
        if a == b:
            return min(7, 4 + (a >= 10) + (a >= 13))
        suited = hole[0][1] == hole[1][1]
        connected = a - b <= 2
        return min(7, int(a >= 11) * 2 + int(b >= 10) + int(suited) + int(connected))
    best = max(score_five(c) for c in combinations(hole + board, 5))
    return min(7, best[0])


class Holdem:
    def __init__(self, stack=40):
        self.start_stack = stack
        self.reset()

    def reset(self):
        self.deck = DECK.copy()
        random.shuffle(self.deck)
        self.hole = [[self.deck.pop(), self.deck.pop()] for _ in range(2)]
        self.board = []
        self.stacks = [self.start_stack] * 2
        self.committed = [0, 0]
        self.street_paid = [0, 0]
        self.street = 0
        self.acted = [False, False]
        self.raises = 0
        self.finished = False
        self.winner = None
        self._pay(0, 1)  # heads-up button posts small blind
        self._pay(1, 2)
        self.to_act = 0
        return self

    @property
    def pot(self):
        return sum(self.committed)

    def _pay(self, p, amount):
        paid = min(self.stacks[p], max(0, amount))
        self.stacks[p] -= paid
        self.committed[p] += paid
        self.street_paid[p] += paid
        return paid

    def to_call(self, p):
        return max(self.street_paid) - self.street_paid[p]

    def actions(self, p):
        call = self.to_call(p)
        acts = ['fold', 'call'] if call else ['check']
        # Restrict raises to at most 2 per street for tractable simulation.
        if self.raises < 2 and self.stacks[p] > call and self.stacks[1-p] > 0:
            effective = min(self.stacks[p], call + self.stacks[1-p])
            if effective > call:
                acts.extend(['half_pot', 'pot', 'all_in'])
        return acts

    def state(self, p):
        call = self.to_call(p)
        return (self.street, hand_bucket(self.hole[p], self.board), p,
                min(5, self.pot // 10), min(4, call // 5),
                min(4, self.stacks[p] // 10), self.raises,
                int(self.street_paid[p] > 0))

    def _showdown(self):
        while len(self.board) < 5:
            self.board.append(self.deck.pop())
        s0 = score_seven(self.hole[0] + self.board)
        s1 = score_seven(self.hole[1] + self.board)
        self.winner = 0 if s0 > s1 else 1 if s1 > s0 else None
        self.finished = True

    def _next_street(self):
        if self.street == 3 or min(self.stacks) == 0:
            self._showdown()
            return
        self.street += 1
        count = 3 if self.street == 1 else 1
        self.board.extend(self.deck.pop() for _ in range(count))
        self.street_paid = [0, 0]
        self.acted = [False, False]
        self.raises = 0
        self.to_act = 1  # big blind acts first postflop

    def step(self, action):
        p = self.to_act
        if action not in self.actions(p):
            raise ValueError(f'Illegal action {action}, legal={self.actions(p)}')
        call = self.to_call(p)
        if action == 'fold':
            self.winner = 1 - p
            self.finished = True
            return
        if action == 'call':
            self._pay(p, call)
        elif action in ('half_pot', 'pot', 'all_in'):
            # Amount is total new chips put in by the acting player.
            if action == 'half_pot':
                amount = call + max(2, (self.pot + call) // 2)
            elif action == 'pot':
                amount = call + max(2, self.pot + call)
            else:
                amount = self.stacks[p]
            amount = min(amount, self.stacks[p], call + self.stacks[1-p])
            self._pay(p, amount)
            self.raises += 1
            self.acted = [False, False]
        self.acted[p] = True
        self.to_act = 1 - p
        if (self.acted[0] and self.acted[1]
                and self.street_paid[0] == self.street_paid[1]):
            self._next_street()

    def reward(self, p):
        if not self.finished:
            raise RuntimeError('Hand not finished')
        if self.winner is None:
            return 0.0
        if self.winner == p:
            return float(self.committed[1-p])
        return -float(self.committed[p])


class MCAgent:
    def __init__(self, epsilon=0.15):
        self.Q = defaultdict(float)
        self.N = defaultdict(int)
        self.epsilon = epsilon

    def choose(self, state, actions, explore=True):
        if explore and random.random() < self.epsilon:
            return random.choice(actions)
        maximum = max(self.Q[(state, a)] for a in actions)
        return random.choice([a for a in actions if self.Q[(state, a)] == maximum])

    def update(self, episode, reward):
        # Undiscounted terminal chip-profit return (gamma=1).
        seen, losses, changes = set(), [], []
        for state, action in episode:
            key = (state, action)
            if key in seen:
                continue
            seen.add(key)
            old = self.Q[key]
            losses.append((reward - old) ** 2)  # pre-update MC prediction loss
            self.N[key] += 1
            self.Q[key] += (reward - old) / self.N[key]
            changes.append(abs(self.Q[key] - old))
        return (sum(losses), sum(changes), len(losses))


def play(agent, game, train=True):
    game.reset()
    episode = []
    while not game.finished:
        p = game.to_act
        acts = game.actions(p)
        if p == 0:
            state = game.state(p)
            action = agent.choose(state, acts, explore=train)
            if train:
                episode.append((state, action))
        else:
            action = random.choice(acts)
        game.step(action)
    reward = game.reward(0)
    if train:
        return reward, agent.update(episode, reward)
    return reward, None


def evaluate(agent, game, n=1000):
    rewards = [play(agent, game, train=False)[0] for _ in range(n)]
    return (sum(r > 0 for r in rewards) / n,
            sum(rewards) / n)


def main():
    parser = argparse.ArgumentParser(description='Measure Monte Carlo convergence in training games.')
    parser.add_argument('--games', type=int, default=200000, help='Number of training hands')
    parser.add_argument('--interval', type=int, default=1000, help='Training hands between checks')
    parser.add_argument('--tolerance', type=float, default=0.1,
                        help='Maximum mean absolute Q-value update in chips')
    parser.add_argument('--patience', type=int, default=3,
                        help='Number of consecutive qualifying checkpoints')
    parser.add_argument('--plot', default='nlhe_convergence.png', help='Output plot path')
    args = parser.parse_args()
    if min(args.games, args.interval, args.patience) < 1:
        parser.error('--games, --interval, and --patience must be positive')
    if not math.isfinite(args.tolerance) or args.tolerance <= 0:
        parser.error('--tolerance must be finite and positive')

    random.seed(42)
    np.random.seed(42)
    agent = MCAgent(epsilon=0.15)
    game = Holdem(stack=40)
    xs, losses, changes, wins, profits = [], [], [], [], []
    t0 = time.perf_counter()
    loss_sum = change_sum = count = 0
    consecutive = 0
    convergence_game = None
    for i in range(1, args.games + 1):
        _, (l, c, n) = play(agent, game)
        loss_sum += l
        change_sum += c
        count += n
        if i % args.interval == 0 or i == args.games:
            win, profit = evaluate(agent, game, n=1000)
            xs.append(i)
            losses.append(loss_sum / max(1, count))
            changes.append(change_sum / max(1, count))
            wins.append(win)
            profits.append(profit)
            print(f'{i:6d} hands | MC MSE={losses[-1]:8.3f} | '
                  f'Q change={changes[-1]:7.4f} | win={win:.1%} | '
                  f'profit/hand={profit:+.3f}')
            if count and changes[-1] <= args.tolerance:
                consecutive += 1
            else:
                consecutive = 0
            if convergence_game is None and consecutive == args.patience:
                convergence_game = i
            loss_sum = change_sum = count = 0
    duration = time.perf_counter() - t0
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    for ax, values, title, ylabel in zip(axes.flat,
          [losses, wins, changes, profits],
          ['Monte Carlo return MSE', 'Evaluation win rate',
           'Mean absolute Q-value update', 'Evaluation profit per hand'],
          ['Squared chips', 'Win fraction', 'Chips', 'Chips']):
        ax.plot(xs, values, marker='o', markersize=3)
        ax.set_title(title)
        ax.set_xlabel('Training hands')
        ax.set_ylabel(ylabel)
        ax.grid(alpha=0.3)
    changes_ax = axes[1, 0]
    changes_ax.axhline(args.tolerance, color='tab:orange', linestyle='--',
                       label=f'Tolerance ({args.tolerance:g} chips)')
    if convergence_game is not None:
        changes_ax.axvline(convergence_game, color='tab:green', linestyle=':',
                           label=f'Confirmed at game {convergence_game:,}')
    changes_ax.legend()
    fig.suptitle('Heads-up No-Limit Texas Hold’em: Monte Carlo Convergence')
    fig.tight_layout()
    fig.savefig(args.plot, dpi=160)
    print(f'\nElapsed: {duration:.2f}s | Learned pairs: {len(agent.N)}')
    criterion = f'Q change ≤ {args.tolerance:g} chips for {args.patience} consecutive checkpoints'
    if convergence_game is None:
        print(f'Convergence criterion unmet after {args.games:,} training games ({criterion}).')
    else:
        print(f'Convergence criterion first met at {convergence_game:,} training games ({criterion}).')
    print(f'Saved {args.plot}')
    plt.show()


if __name__ == '__main__':
    main()
