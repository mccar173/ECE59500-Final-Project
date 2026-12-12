
import argparse
import math
import random
import time
from collections import defaultdict

import matplotlib.pyplot as plt
import numpy as np
import rlcard


# -----------------------------------------
# Monte Carlo Agent
# -----------------------------------------

class MCAgent:

    def __init__(self, epsilon=0.15):
        self.Q = defaultdict(float)
        self.N = defaultdict(int)
        self.epsilon = epsilon

    def choose(self, state, actions, explore=True):

        # Epsilon-greedy action selection
        if explore and random.random() < self.epsilon:
            return random.choice(actions)

        maximum = max(
            self.Q[(state, action)]
            for action in actions
        )

        best_actions = [
            action for action in actions
            if self.Q[(state, action)] == maximum
        ]

        return random.choice(best_actions)

    def update(self, episode, reward):

        # Undiscounted terminal chip-profit return
        seen = set()
        losses = []
        changes = []

        for state, action in episode:

            key = (state, action)

            if key in seen:
                continue

            seen.add(key)

            old = self.Q[key]

            # Pre-update MC prediction loss
            losses.append((reward - old) ** 2)

            self.N[key] += 1

            self.Q[key] += (
                reward - old
            ) / self.N[key]

            changes.append(
                abs(self.Q[key] - old)
            )

        return (
            sum(losses),
            sum(changes),
            len(losses)
        )


# -----------------------------------------
# RLCard Environment
# -----------------------------------------

def create_environment():

    env = rlcard.make(
        'no-limit-holdem',
        config={
            'game_num_players': 2,
            'chips_for_each': 40,
            'dealer_id': None
        }
    )

    return env


# -----------------------------------------
# State Representation
# -----------------------------------------

def get_state(env, state):

    observation = tuple(
        np.asarray(state['obs']).flatten().tolist()
    )

    stage = env.game.stage.value

    pot = env.game.dealer.pot

    stacks = tuple(
        player.remained_chips
        for player in env.game.players
    )

    legal_actions = tuple(
        sorted(state['legal_actions'].keys())
    )

    return (
        observation,
        stage,
        pot,
        stacks,
        legal_actions
    )


# -----------------------------------------
# Play One Poker Hand
# -----------------------------------------

def play(agent, env, train=True):

    # Randomize dealer/button each hand
    env.game.dealer_id = None

    state, player = env.reset()

    episode = []

    while not env.is_over():

        current_state = env.get_state(player)

        legal_actions = list(
            current_state['legal_actions'].keys()
        )

        if player == 0:

            encoded_state = get_state(
                env,
                current_state
            )

            action = agent.choose(
                encoded_state,
                legal_actions,
                explore=train
            )

            if train:
                episode.append((
                    encoded_state,
                    action
                ))

        else:

            # Random opponent
            action = random.choice(legal_actions)

        state, player = env.step(action)

    # Get terminal chip profit
    rewards = env.get_payoffs()

    reward = float(rewards[0])

    if train:

        update_data = agent.update(
            episode,
            reward
        )

        return reward, update_data

    return reward, None


# -----------------------------------------
# Evaluation
# -----------------------------------------

def evaluate(agent, env, n=1000):

    rewards = []

    for _ in range(n):

        reward, _ = play(
            agent,
            env,
            train=False
        )

        rewards.append(reward)

    win_rate = sum(
        reward > 0 for reward in rewards
    ) / n

    average_profit = sum(rewards) / n

    return win_rate, average_profit


# -----------------------------------------
# Main Training
# -----------------------------------------

def main():

    parser = argparse.ArgumentParser(
        description='Measure Monte Carlo convergence using RLCard.'
    )

    parser.add_argument(
        '--games',
        type=int,
        default=2000000,
        help='Number of training hands'
    )

    parser.add_argument(
        '--interval',
        type=int,
        default=1000,
        help='Training hands between checks'
    )

    parser.add_argument(
        '--tolerance',
        type=float,
        default=0.1,
        help='Maximum mean absolute Q-value update in chips'
    )

    parser.add_argument(
        '--patience',
        type=int,
        default=3,
        help='Consecutive qualifying checkpoints'
    )

    parser.add_argument(
        '--eval-hands',
        type=int,
        default=1000,
        help='Number of evaluation hands per checkpoint'
    )

    parser.add_argument(
        '--plot',
        default='nlhe_convergence_rlcard.png',
        help='Output plot path'
    )

    args = parser.parse_args()

    if min(
        args.games,
        args.interval,
        args.patience,
        args.eval_hands
    ) < 1:
        parser.error(
            'Games, interval, patience, and eval-hands must be positive.'
        )

    if (
        not math.isfinite(args.tolerance)
        or args.tolerance <= 0
    ):
        parser.error(
            'Tolerance must be finite and positive.'
        )

    # Reproducibility
    random.seed(42)
    np.random.seed(42)

    # Create environment and agent
    env = create_environment()

    agent = MCAgent(epsilon=0.15)

    print('Training Monte Carlo No-Limit Holdem using RLCard.')

    print(f'Players: {env.num_players}')
    print(f'Actions: {env.num_actions}')
    print('Starting Stack: 40 chips')
    print('Small Blind: 1 chip')
    print('Big Blind: 2 chips')

    # -------------------------------------
    # Convergence tracking
    # -------------------------------------

    xs = []

    losses = []
    changes = []
    wins = []
    profits = []
    training_rewards = []

    loss_sum = 0.0
    change_sum = 0.0
    count = 0

    # Training reward tracking
    reward_sum = 0.0
    reward_count = 0

    # Overall training reward tracking
    total_training_reward = 0.0
    total_training_hands = 0

    consecutive = 0
    convergence_game = None

    start_time = time.perf_counter()

    # -------------------------------------
    # Training loop
    # -------------------------------------

    for i in range(1, args.games + 1):

        training_reward, (loss, change, n) = play(
            agent,
            env,
            train=True
        )

        loss_sum += loss
        change_sum += change
        count += n

        # Track interval training rewards
        reward_sum += training_reward
        reward_count += 1

        # Track overall training rewards
        total_training_reward += training_reward
        total_training_hands += 1

        if (
            i % args.interval != 0
            and i != args.games
        ):
            continue

        # Evaluate current policy
        win_rate, average_profit = evaluate(
            agent,
            env,
            n=args.eval_hands
        )

        # Calculate training averages
        average_loss = (
            loss_sum / count if count else 0.0
        )

        average_change = (
            change_sum / count if count else 0.0
        )

        # Average training reward for this interval
        average_reward = (
            reward_sum / reward_count
            if reward_count else 0.0
        )

        xs.append(i)

        losses.append(average_loss)
        changes.append(average_change)
        wins.append(win_rate)
        profits.append(average_profit)
        training_rewards.append(average_reward)

        print(
            f'{i:7,} hands | '
            f'MC MSE = {average_loss:8.3f} | '
            f'Q Change = {average_change:7.4f} | '
            f'Win = {win_rate:.1%} | '
            f'Profit/Hand = {average_profit:+.3f} | '
            f'Train Reward = {average_reward:+.3f}'
        )

        # ---------------------------------
        # Convergence detection
        # ---------------------------------

        if (
            count > 0
            and average_change <= args.tolerance
        ):
            consecutive += 1
        else:
            consecutive = 0

        if (
            convergence_game is None
            and consecutive >= args.patience
        ):
            convergence_game = i

        # Reset interval accumulators
        loss_sum = 0.0
        change_sum = 0.0
        count = 0

        reward_sum = 0.0
        reward_count = 0

    # -------------------------------------
    # Training results
    # -------------------------------------

    duration = time.perf_counter() - start_time

    print('\nTraining Complete!')

    print(f'Total Training Hands: {args.games:,}')

    print(
        f'Evaluation Hands per Checkpoint: '
        f'{args.eval_hands:,}'
    )

    print(f'Training Time: {duration:.2f} seconds')

    print(
        f'Training Speed: '
        f'{args.games / duration:,.2f} hands/second'
    )

    print(
        f'Learned State-Action Pairs: '
        f'{len(agent.N):,}'
    )

    if convergence_game is None:

        print(
            'Convergence criterion was not met.'
        )

    else:

        print(
            f'Convergence Game: {convergence_game:,}'
        )

    # -------------------------------------
    # Final Average Training Reward
    # -------------------------------------

    final_training_reward = (
        total_training_reward / total_training_hands
        if total_training_hands else 0.0
    )

    print('\n========== FINAL RESULTS ==========')

    print(
        f'Final Average Training Reward: '
        f'{final_training_reward:+.3f} chips/hand'
    )

    # -------------------------------------
    # Final Policy Evaluation
    # -------------------------------------

    final_win_rate, final_average_reward = evaluate(
        agent,
        env,
        n=args.eval_hands
    )

    print(
        f'Final Evaluation Hands: '
        f'{args.eval_hands:,}'
    )

    print(
        f'Final Evaluation Win Rate: '
        f'{final_win_rate:.2%}'
    )

    print(
        f'Final Average Evaluation Reward: '
        f'{final_average_reward:+.3f} chips/hand'
    )

    print('===================================\n')

    # -------------------------------------
    # Plot convergence
    # -------------------------------------

    fig, axes = plt.subplots(
        3, 2,
        figsize=(12, 12)
    )

    plot_data = [
        (
            losses,
            'Monte Carlo Return MSE',
            'Squared chips'
        ),
        (
            wins,
            'Evaluation Win Rate',
            'Win fraction'
        ),
        (
            changes,
            'Mean Absolute Q-value Update',
            'Chips'
        ),
        (
            profits,
            'Evaluation Profit per Hand',
            'Chips'
        ),
        (
            training_rewards,
            'Average Training Reward per Hand',
            'Chips'
        )
    ]

    for ax, (values, title, ylabel) in zip(
        axes.flat,
        plot_data
    ):

        ax.plot(
            xs,
            values,
            marker='o',
            markersize=3
        )

        ax.set_title(title)
        ax.set_xlabel('Training Hands')
        ax.set_ylabel(ylabel)
        ax.grid(alpha=0.3)

    # Q-value convergence threshold
    changes_ax = axes[1, 0]

    changes_ax.axhline(
        args.tolerance,
        linestyle='--',
        label=f'Tolerance ({args.tolerance:g} chips)'
    )

    if convergence_game is not None:

        changes_ax.axvline(
            convergence_game,
            linestyle=':',
            label=f'Convergence at {convergence_game:,}'
        )

    changes_ax.legend()

    # Hide unused sixth subplot
    axes[2, 1].axis('off')

    fig.suptitle(
        'Heads-up No-Limit Texas Holdem: RLCard Monte Carlo'
    )

    fig.tight_layout()

    fig.savefig(
        args.plot,
        dpi=160
    )

    print(f'Saved convergence plot: {args.plot}')

    plt.show()


if __name__ == '__main__':
    main()
