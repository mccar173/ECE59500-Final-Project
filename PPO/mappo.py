# source: https://stable-baselines3.readthedocs.io/en/master/modules/ppo.html

# @article{SuperSuit,
#   Title = {SuperSuit: Simple Microwrappers for Reinforcement Learning Environments},
#   Author = {Terry, J K and Black, Benjamin and Hari, Ananth},
#   journal={arXiv preprint arXiv:2008.08932},
#   year={2020}
# }

import rlcard
from rlcard.agents import RandomAgent
from rlcard.envs.uno import UnoEnv 
from rlcard.games.uno.utils import ACTION_SPACE, ACTION_LIST

from rlcard.games.nolimitholdem import Action
from rlcard.games.nolimitholdem.game import Stage
from rlcard.games.limitholdem.game import PlayerStatus

from sb3_contrib import MaskablePPO
from sb3_contrib.common.maskable.evaluation import evaluate_policy
from sb3_contrib.common.maskable.utils import get_action_masks
from sb3_contrib.common.wrappers import ActionMasker
from stable_baselines3.common.env_checker import check_env

import numpy as np

from gymnasium import spaces
import gymnasium
import random

from stable_baselines3.common.logger import configure
import pandas as pd
import matplotlib.pyplot as plt

# This is the wrapper around the Gymnasium environment for Uno
class Uno(gymnasium.Env):
    def __init__(self, env):
        super().__init__()
        # Add in the observation and action space to make it a Gymnasium environment
        self.observation_space = spaces.Box(0, 100, shape=(4, 4, 15), dtype=np.int64) 
        self.action_space = spaces.Discrete(61)
        self.env = env
    
    def reset(self, seed=42, options={}):
        super().reset(seed=seed)
        state, player_id = self.env.game.init_game()
        self.action_recorder = []
        observation = self.env._extract_state(state)
        keys = {'obs'}
        obs = {k: v for k, v in observation.items() if k in keys}
        obs = obs.pop("obs")
        info = {'player_id': player_id} | observation
        
        # Modify the return to get the observation and info expected for Gymnasium environment
        return obs, info

    def step(self, action, raw_action=False):
        if not raw_action:
            action = self.env._decode_action(action)

        self.env.timestep += 1   
        self.action_recorder.append((self.env.get_player_id(), action))
        next_state, next_player_id = self.env.game.step(action)
        # modify the step to get the proper information for Gymnasium environment
        observation = self.env._extract_state(next_state)
        keys = {'obs'}
        obs = {k: v for k, v in observation.items() if k in keys}
        obs = obs.pop("obs")
        
        
        reward = float(self.env.get_payoffs()[self.env.get_player_id()])
        terminated = self.env.is_over()
        truncated = False
        info = {'player_id': next_player_id} | observation

        # determine if the agent won
        if terminated and (self.env.get_payoffs()[0] == 1):
            reward = 1

        # Loop through the rest of the players and play for them until the PPO agent is the next player
        if not terminated:
            player_id = next_player_id
            while(player_id != 0):
                action = random.choice(list(info['legal_actions']))
                obs, reward, terminated, truncated, info = self.step(action)
                player_id = info['player_id']
                if terminated:
                    terminated = True
                    break
       
        return obs, reward, terminated, truncated, info
    
# Wrapper class for Poker to modify to Gymnasium environment
class Poker(gymnasium.Env):
    def __init__(self, env):
        super().__init__()
        # Create the observation and action space that are required
        observation = np.ones(54)
        observation = observation * 2
        observation[52] = 1000
        observation[53] = 1000
        self.observation_space = spaces.MultiDiscrete(observation)
        self.action_space = spaces.Discrete(5)
        self.env = env
        self.stage = self.env.game.stage
        self.fold = 0
    
    def reset(self, seed=42, options={}):
        super().reset(seed=seed)
        state, player_id = self.env.game.init_game()
        self.action_recorder = []
        observation = self.env._extract_state(state)
        # modify observation and info to return properly for Gymnasium environment
        obs = observation['obs']
        obs = obs.astype(int)
        info = {'player_id': player_id} | observation
        return obs, info

    def step(self, action, raw_action=False):
        if not raw_action:
            action = int(action)
            action = self.env._decode_action(action)

        self.env.timestep += 1
    
        
        self.action_recorder.append((self.env.get_player_id(), action))
        next_state, next_player_id = self.env.game.step(action)

        # modify to get proper return for Gymnasium environment
        observation = self.env._extract_state(next_state)
        obs = observation['obs']
        obs = obs.astype(int)
        self.stage = self.env.game.stage
        terminated = self.env.is_over()        
        truncated = False
        info = {'player_id': next_player_id} | observation
        
        # get reward when game is over
        if terminated: 
            reward = float(self.env.get_payoffs()[0])
                
        else:
            reward = 0

        # loop through oponents moves so that the PPO agent is only training agent 0
        if not terminated:
            player_id = next_player_id
            while(player_id != 0):
                action = random.choice(list(info['legal_actions']))
                obs, reward, terminated, truncated, info = self.step(action)
                player_id = info['player_id']
                if terminated:
                    break
        return obs, reward, terminated, truncated, info
 
# masking functio to hide illegal Uno actions
def masking_fn(env):
    legal_actions = env.env.game.get_legal_actions()
    action_id = [ACTION_SPACE[legal_id] for legal_id in legal_actions]
    mask = []
    mask = [True if i in action_id else False for i in range(0, 61)]
    return mask

# masking function to hide illegal Poker actions
def poker_masking_fn(env):
    legal_actions = env.env.game.get_legal_actions()
    action_id = [i.value for i in legal_actions]
    mask = [True if i in action_id else False for i in range(0, 5)]
    return mask

# Graphing function
def set_reward_ylim(ax, curves, burn_in=0.05, pad=0.15):
    """Fit y-limits to the curves, ignoring the noisy first `burn_in` fraction of games."""
    settled = [c[int(len(c) * burn_in):] for c in curves if len(c) > 0]
    peak = max(np.max(np.abs(c)) for c in settled if len(c) > 0)
    peak = peak * (1 + pad) if peak > 0 else 1.0
    ax.set_ylim(-peak, peak)
    
# Original graphing function, no longer used
def graphResults(win_percentage, agent_wins, num_players, num_games, game, agent_rewards):
    random_wins = [0, 0, 0]
    reward_curves = []

    fig, (ax_win, ax_reward) = plt.subplots(2, 1, figsize=(10, 9), sharex=True)

    for k in range(0, num_players - 1):
        rewards, lengths = win_percentage[f'{k + 2} Players']

        rewards = [float(r) for r in rewards]
        lengths = [int(l) for l in lengths]

        ppo_wins = sum(r > 0 for r in rewards)
        random_wins[k] = sum(w > 0 for w in agent_wins[k])
        print(f"{f'{k + 2} Players'}: ")
        print(f"     Random Number of Wins: {random_wins[k]}/{num_games} ({random_wins[k]/num_games:.0%})")
        print(f"     PPO Number of Wins: {ppo_wins}/{len(rewards)} ({ppo_wins / len(rewards):.0%})")
        print(f"     Average Length: {sum(lengths) / len(lengths):.1f}")

        ppo_games = np.arange(1, len(rewards) + 1)
        ppo_running = np.cumsum(np.array(rewards) > 0) / ppo_games * 100

        rand_rewards = np.array(agent_rewards[k], dtype=float)
        rand_games = np.arange(1, len(rand_rewards) + 1)
        rand_running = np.cumsum(rand_rewards > 0) / rand_games * 100

        line, = ax_win.plot(ppo_games, ppo_running, linewidth=2,
                            label=f'PPO, {k + 2} Players ({ppo_running[-1]:.0f}%)')
        color = line.get_color()
        ax_win.plot(rand_games, rand_running, linestyle='--', color=color, alpha=0.6,
                    label=f'Random, {k + 2} Players ({rand_running[-1]:.0f}%)')

        ppo_avg_reward = np.cumsum(rewards) / ppo_games
        rand_avg_reward = np.cumsum(rand_rewards) / rand_games
        reward_curves += [ppo_avg_reward, rand_avg_reward]

        ax_reward.plot(ppo_games, ppo_avg_reward, linewidth=2, color=color,
                       label=f'PPO, {k + 2} Players ({ppo_avg_reward[-1]:.2f})')
        ax_reward.plot(rand_games, rand_avg_reward, linestyle='--', color=color, alpha=0.6,
                       label=f'Random, {k + 2} Players ({rand_avg_reward[-1]:.2f})')

    if game == 'Uno':
        set_reward_ylim(ax_reward, reward_curves)

    ax_win.set_ylabel('Average win %')
    ax_win.set_ylim(0, 100)
    ax_win.set_title(f'{game}: Average win rate over {num_games} games')
    ax_win.grid(alpha=0.3)
    ax_win.spines[['top', 'right']].set_visible(False)
    ax_win.legend(frameon=False, ncol=3, fontsize=9)

    ax_reward.axhline(0, color='gray', linewidth=1, alpha=0.5)   
    ax_reward.set_xlabel('Game')
    ax_reward.set_ylabel('Average Reward')
    ax_reward.set_title(f'{game}: Average reward over {num_games} Games')
    ax_reward.grid(alpha=0.3)
    ax_reward.spines[['top', 'right']].set_visible(False)
    ax_reward.legend(frameon=False, ncol=3, fontsize=9)

    fig.tight_layout()
    #fig.savefig('win_rate_and_reward_vs_games.png', dpi=150)
    plt.show()

# Graph results of Uno
def graphUno(win_percentage, agent_wins, agent_rewards, num_players, num_games):
    fig, (ax_win, ax_reward) = plt.subplots(2, 1, figsize=(10, 9), sharex=True)

    for k in range(num_players - 1):
        rewards, lengths = win_percentage[f'{k + 2} Players']
        rewards = np.array([float(r) for r in rewards])        # PPO, agent 0 per game
        lengths = [int(l) for l in lengths]
        rand = np.array(agent_rewards[k], dtype=float)         # Random, agent 0 per game

        games = np.arange(1, len(rewards) + 1)
        rand_games = np.arange(1, len(rand) + 1)

        ppo_wins = int((rewards > 0).sum())
        random_wins = agent_wins[k][0]                         # agent 0's win count
        print(f"{f'{k + 2} Players'}: ")
        print(f"     Random Number of Wins: {random_wins}/{num_games} ({random_wins/num_games:.0%})")
        print(f"     PPO Number of Wins: {ppo_wins}/{len(rewards)} ({ppo_wins / len(rewards):.0%})")
        print(f"     Average Length: {sum(lengths) / len(lengths):.1f}")

        ppo_running = np.cumsum(rewards > 0) / games * 100
        rand_running = np.cumsum(rand == 1) / rand_games * 100
        ppo_avg = np.cumsum(rewards) / games
        rand_avg = np.cumsum(rand) / rand_games

        # win rate
        line, = ax_win.plot(games, ppo_running, linewidth=2,
                            label=f'PPO, {k + 2} Players ({ppo_running[-1]:.0f}%)')
        c = line.get_color()
        ax_win.plot(rand_games, rand_running, linestyle='--', color=c, alpha=0.6,
                    label=f'Random, {k + 2} Players ({rand_running[-1]:.0f}%)')

        # average reward
        ax_reward.plot(games, ppo_avg, linewidth=2, color=c,
                       label=f'PPO, {k + 2} Players ({ppo_avg[-1]:.2f})')
        ax_reward.plot(rand_games, rand_avg, linestyle='--', color=c, alpha=0.6,
                       label=f'Random, {k + 2} Players ({rand_avg[-1]:.2f})')

    ax_win.set_ylabel('Average win %')
    ax_win.set_ylim(0, 100)
    ax_win.set_title(f'Uno: Average win rate over {num_games} games')

    ax_reward.axhline(0, color='gray', linewidth=1, alpha=0.5)
    ax_reward.set_xlabel('Game')
    ax_reward.set_ylabel('Average reward')
    ax_reward.set_ylim(-1, 1)
    ax_reward.set_title(f'Uno: Average reward over {num_games} games')

    for ax in (ax_win, ax_reward):
        ax.grid(alpha=0.3)
        ax.spines[['top', 'right']].set_visible(False)
        ax.legend(frameon=False, ncol=3, fontsize=9)

    fig.tight_layout()
    fig.savefig('uno_win_rate_and_reward.png', dpi=150)
    plt.show()

# Graph Poker results
def graphPoker(win_percentage, agent_wins, agent_reward, num_players, num_games):
    fig, (ax_win, ax_reward) = plt.subplots(2, 1, figsize=(10, 9), sharex=True)

    for k in range(num_players - 1):
        rewards, lengths = win_percentage[f'{k + 2} Players']
        rewards = np.array([float(r) for r in rewards])        # PPO, agent 0 per game
        lengths = [int(l) for l in lengths]
        rand = np.array(agent_wins[k], dtype=float)            # Random, agent 0 per game

        games = np.arange(1, len(rewards) + 1)
        rand_games = np.arange(1, len(rand) + 1)

        ppo_wins = int((rewards > 0).sum())
        random_wins = int((rand > 0).sum())
        print(f"{f'{k + 2} Players'}: ")
        print(f"     Random Number of Wins: {random_wins}/{num_games} ({random_wins/num_games:.0%})")
        print(f"     PPO Number of Wins: {ppo_wins}/{len(rewards)} ({ppo_wins / len(rewards):.0%})")
        print(f"     Average Length: {sum(lengths) / len(lengths):.1f}")

        ppo_running = np.cumsum(rewards > 0) / games * 100
        rand_running = np.cumsum(rand > 0) / rand_games * 100
        ppo_cum = np.cumsum(rewards) / games
        rand_cum = np.cumsum(rand) / rand_games

        # win rate
        line, = ax_win.plot(games, ppo_running, linewidth=2,
                            label=f'PPO, {k + 2} Players ({ppo_running[-1]:.0f}%)')
        c = line.get_color()
        ax_win.plot(rand_games, rand_running, linestyle='--', color=c, alpha=0.6,
                    label=f'Random, {k + 2} Players ({rand_running[-1]:.0f}%)')

        # cumulative reward
        ax_reward.plot(games, ppo_cum, linewidth=2, color=c,
                       label=f'PPO, {k + 2} Players ({ppo_cum[-1]:.0f})')
        ax_reward.plot(rand_games, rand_cum, linestyle='--', color=c, alpha=0.6,
                       label=f'Random, {k + 2} Players ({rand_cum[-1]:.0f})')

    skip = num_games // 10                                   # ignore first 10% of games
    lines = [l.get_ydata()[skip:] for l in ax_reward.get_lines()]
    lo = min(l.min() for l in lines if len(l))
    hi = max(l.max() for l in lines if len(l))
    pad = 0.15 * (hi - lo)

    ax_reward.set_ylim(min(lo, 0) - pad, max(hi, 0) + pad)
    ax_win.set_ylabel('Average win %')
    ax_win.set_ylim(0, 100)
    ax_win.set_title(f'Poker: Average win rate over {num_games} games')

    ax_reward.axhline(0, color='gray', linewidth=1, alpha=0.5)
    ax_reward.set_xlabel('Game')
    ax_reward.set_ylabel('Average reward (chips)')
    ax_reward.set_title(f'Poker: Average reward over {num_games} games')

    for ax in (ax_win, ax_reward):
        ax.grid(alpha=0.3)
        ax.spines[['top', 'right']].set_visible(False)
        ax.legend(frameon=False, ncol=3, fontsize=9)

    fig.tight_layout()
    fig.savefig('poker_win_rate_and_reward.png', dpi=150)
    plt.show()

# Play Uno
def playUno():
    num_games = 1000
    num_players = 3
    win_percentage = {'2 Players': (0,0), '3 Players': (0,0), '4 Players': (0,0)}
    agent_wins = [[0, 0, 0, 0, 0], [0, 0, 0, 0, 0], [0, 0, 0, 0, 0], [0, 0, 0, 0, 0]]
    agent_rewards = [[], []]

    
    for i in range(2, num_players+1):
        # run a game of random agents for the number of players dictated by i and get the wins and rewards
        env = rlcard.make('uno', config={'game_num_players': i, 'single_agent_mode': True})
        env.game.num_players = i
        env.num_players = i
        print(env.game.get_num_players())
        agent = RandomAgent(num_actions=env.num_actions)
        env.set_agents([agent for i in range(0, env.num_players)])
        for j in range(0, num_games):
            _, payoffs = env.run()
            wins = payoffs.tolist()
            for l in range(0, len(wins)):
                if wins[l] == 1:
                    agent_wins[i - 2][l] += 1
            agent_rewards[i - 2].append(wins[0])
    
        # create the environment
        uno_env = Uno(env)
        masked_env = ActionMasker(uno_env, masking_fn)
        model = MaskablePPO("MlpPolicy", masked_env, gamma=0.99, seed=42, verbose=2, tensorboard_log='./ppo_logs/')
        # train the PPO agent
        model.learn(1_000_000)

        # get results of PPO evaluation
        win_percentage[f'{i} Players'] = evaluate_policy(model, masked_env, n_eval_episodes=num_games, return_episode_rewards=True)

    graphUno(win_percentage, agent_wins, agent_rewards, num_players, num_games)

   
def playPoker():
    num_games = 1000
    win_percentage = {'2 Players': (0,0), '3 Players': (0,0), '4 Players': (0,0)}
    agent_reward = [[0, 0, 0, 0, 0], [0, 0, 0, 0, 0], [0, 0, 0, 0, 0], [0, 0, 0, 0, 0]]
    num_players = 3
    agent_wins = [[], []]
 
    for i in range(2, num_players + 1):
        env = rlcard.make('no-limit-holdem', config={'game_num_players': i, 'single_agent_mode': True})
        env.game.num_players = i
        env.num_players = i
        print(env.game.get_num_players())
        agent = RandomAgent(num_actions=env.num_actions)
        env.set_agents([agent for i in range(0, env.num_players)])
        # run a game of random agents for the number of players dictated by i
        for _ in range(0, num_games):
            _, payoffs = env.run()
            wins = payoffs.tolist()
            # get the reward and whether or not the agent won
            for l in range(0, len(wins)):
                agent_reward[i - 2][l] += wins[l]
            agent_wins[i - 2].append(wins[0])
    
        # create the environment
        poker_env = Poker(env)
        masked_env = ActionMasker(poker_env, poker_masking_fn)
        model = MaskablePPO("MlpPolicy", masked_env, gamma=0.99, seed=42, verbose=2, tensorboard_log='./ppo_logs_poker/')
        # train the environment
        model.learn(100_000)

        # get evaluation
        win_percentage[f'{i} Players'] = evaluate_policy(model, masked_env, n_eval_episodes=num_games, return_episode_rewards=True)

    graphPoker(win_percentage, agent_wins, agent_reward, num_players, num_games)

def main():
    playUno()
    playPoker()

if __name__ == "__main__":
    main()

