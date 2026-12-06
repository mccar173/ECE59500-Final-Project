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
import pettingzoo

import ray
from ray.rllib.algorithms.ppo import PPOConfig
from ray.rllib.policy.policy import Policy
from ray.rllib.models.preprocessors import get_preprocessor
from ray.rllib.env.wrappers.pettingzoo_env import PettingZooEnv


from sb3_contrib import MaskablePPO
from sb3_contrib.common.envs import InvalidActionEnvDiscrete
from sb3_contrib.common.maskable.evaluation import evaluate_policy
from sb3_contrib.common.maskable.utils import get_action_masks
from sb3_contrib.common.wrappers import ActionMasker
from stable_baselines3.common.monitor import Monitor
# This is a drop-in replacement for EvalCallback
from sb3_contrib.common.maskable.callbacks import MaskableEvalCallback
from stable_baselines3.common.env_checker import check_env

import numpy as np
from rlcard.utils import (
    set_seed,
    tournament,
    Logger,
    plot_curve,
)

from gymnasium import spaces
import gymnasium
import random

from stable_baselines3.common.logger import configure
import pandas as pd
import matplotlib.pyplot as plt


class Uno(gymnasium.Env):
    def __init__(self, env):
        super().__init__()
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
        # obs['action_mask'] = obs.pop("legal_actions")

        info = {'player_id': player_id} | observation
        
        return obs, info

    def step(self, action, raw_action=False):
        if not raw_action:
            action = self.env._decode_action(action)

        self.env.timestep += 1
        # Record the action for human interface
        
        self.action_recorder.append((self.env.get_player_id(), action))
        next_state, next_player_id = self.env.game.step(action)
        observation = self.env._extract_state(next_state)
        keys = {'obs'}
        obs = {k: v for k, v in observation.items() if k in keys}
        obs = obs.pop("obs")
        # obs['action_mask'] = obs.pop("legal_actions")
        # print(observation['raw_obs'])
        reward = float(self.env.get_payoffs()[self.env.get_player_id()])
        terminated = self.env.is_over()
        #print(f"Player is: {self.env.get_player_id()} Payoff Is: {self.env.get_payoffs()} Reward is: {reward} Terminated: {terminated}")
        truncated = False
        info = {'player_id': next_player_id} | observation
        if terminated and (self.env.get_payoffs()[0] == 1):
            reward = 1
            #print(f"Terminated Winner Is: {self.env.get_player_id()} Reward is: {reward}")
        if not terminated:
            player_id = next_player_id
            while(player_id != 0):
                action = random.choice(list(info['legal_actions']))
                obs, reward, terminated, truncated, info = self.step(action)
                player_id = info['player_id']
                if terminated:
                    # print(f"Winner is: {self.env.game.round.winner} Reward is: {reward}")
                    terminated = True
                    break
       
        return obs, reward, terminated, truncated, info
    
class Poker(gymnasium.Env):
    def __init__(self, env):
        super().__init__()
        self.observation_space = spaces.Discrete(53) 
        self.action_space = spaces.Discrete(6)
        self.env = env
    
    def reset(self, seed=42, options={}):
        super().reset(seed=seed)
        state, player_id = self.env.game.init_game()
        self.action_recorder = []
        observation = self.env._extract_state(state)
        keys = {'obs'}
        obs = {k: v for k, v in observation.items() if k in keys}
        obs = obs.pop("obs")
        # obs['action_mask'] = obs.pop("legal_actions")

        info = {'player_id': player_id} | observation
        
        return obs, info

    def step(self, action, raw_action=False):
        if not raw_action:
            action = self.env._decode_action(action)

        self.env.timestep += 1
        # Record the action for human interface
        
        self.action_recorder.append((self.env.get_player_id(), action))
        next_state, next_player_id = self.env.game.step(action)
        observation = self.env._extract_state(next_state)
        keys = {'obs'}
        obs = {k: v for k, v in observation.items() if k in keys}
        obs = obs.pop("obs")
        # obs['action_mask'] = obs.pop("legal_actions")
        # print(observation['raw_obs'])
        reward = float(self.env.get_payoffs()[self.env.get_player_id()])
        terminated = self.env.is_over()
        #print(f"Player is: {self.env.get_player_id()} Payoff Is: {self.env.get_payoffs()} Reward is: {reward} Terminated: {terminated}")
        truncated = False
        info = {'player_id': next_player_id} | observation
        if terminated and (self.env.get_payoffs()[0] == 1):
            reward = 1
            #print(f"Terminated Winner Is: {self.env.get_player_id()} Reward is: {reward}")
        if not terminated:
            player_id = next_player_id
            while(player_id != 0):
                action = random.choice(list(info['legal_actions']))
                obs, reward, terminated, truncated, info = self.step(action)
                player_id = info['player_id']
                if terminated:
                    # print(f"Winner is: {self.env.game.round.winner} Reward is: {reward}")
                    terminated = True
                    break
       
        return obs, reward, terminated, truncated, info
 

def masking_fn(uno_env):
    legal_actions = uno_env.env.game.get_legal_actions()
    action_id = [ACTION_SPACE[legal_id] for legal_id in legal_actions]
    mask = []
    mask = [True if i in action_id else False for i in range(0, 61)]
    #print(mask)
    return mask
    

def playUno():
    #np.set_printoptions(legacy=1.25)
    num_games = 1000
    win_percentage = {'2 Players': (0,0), '3 Players': (0,0), '4 Players': (0,0)}
    agent_wins = [[0, 0, 0, 0, 0], [0, 0, 0, 0, 0], [0, 0, 0, 0, 0], [0, 0, 0, 0, 0]]
    for i in range(2, 6):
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
                    #print(f"Wins: {wins} Player 0: {wins[0]} Player 1: {wins[1]} J: {j} L: {l}")
                    agent_wins[i - 2][l] += 1
    
        #env.reset()
        # env.run(is_training=False)
        uno_env = Uno(env)
        masked_env = ActionMasker(uno_env, masking_fn)
        log_dir = "./logs/"
        model = MaskablePPO("MlpPolicy", masked_env, gamma=0.9, seed=42, verbose=2)
        model.set_logger(configure(log_dir, ["stdout", "csv"]))
        model.learn(5_000)

        df = pd.read_csv(log_dir + "progress.csv")
        df = df.dropna(subset=["train/entropy_loss"])  # first row has no train stats yet
        df = pd.read_csv(log_dir + "progress.csv")
        print(df.columns.tolist())
        print(len(df))

        plt.plot(df["time/total_timesteps"], df["train/entropy_loss"])
        plt.xlabel("Timesteps")
        plt.ylabel("Entropy Loss")
        plt.title(f"Entropy Loss over Training for {i} Players")
        plt.grid(alpha=0.3)
        plt.show()
        
        #env.run()
        win_percentage[f'{i} Players'] = evaluate_policy(model, masked_env, n_eval_episodes=1000)

    #print(agent_wins)

    for k in range(0, len(agent_wins)):
        rewards, lengths = win_percentage[f'{k + 2} Players']

        rewards = [float(r) for r in rewards]
        lengths = [int(l) for l in lengths]

        ppo_wins = sum(r > 0 for r in rewards)
        print(f"{f'{k + 2} Players'}: ")
        print(f"     Random Number of Wins: {agent_wins[k][0]}/{num_games} ({agent_wins[k][0]/num_games:.0%})")
        print(f"     PPO Number of Wins: {ppo_wins}/{len(rewards)} ({ppo_wins / len(rewards):.0%})")
        #print(f"  rewards: {rewards}")
        #print(f"  lengths: {lengths}  (avg {sum(lengths) / len(lengths):.1f} turns)")
        print(f"     Average Length: {sum(lengths) / len(lengths):.1f}")

def playPoker():
    num_games = 10 
    win_percentage = {'2 Players': (0,0), '3 Players': (0,0), '4 Players': (0,0)}
    agent_wins = [[0, 0, 0, 0, 0], [0, 0, 0, 0, 0], [0, 0, 0, 0, 0], [0, 0, 0, 0, 0]]
    for i in range(2, 3):
        env = rlcard.make('nolimitholdem', config={'game_num_players': i, 'single_agent_mode': True})
        env.game.num_players = i
        env.num_players = i
        print(env.game.get_num_players())
        agent = RandomAgent(num_actions=env.num_actions)
        env.set_agents([agent for i in range(0, env.num_players)])
        for j in range(0, num_games):
            _, payoffs = env.run()
            wins = payoffs.tolist()
            print(wins)

def main():
    playPoker()

if __name__ == "__main__":
    main()

