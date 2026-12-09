#sources: https://gymnasium.farama.org/tutorials/gymnasium_basics/implementing_custom_wrappers/
# PPO algorithm example: https://sb3-contrib.readthedocs.io/en/master/modules/ppo_mask.html#example

from sb3_contrib import MaskablePPO
from sb3_contrib.common.envs import InvalidActionEnvDiscrete
from sb3_contrib.common.maskable.evaluation import evaluate_policy
from sb3_contrib.common.maskable.utils import get_action_masks
# This is a drop-in replacement for EvalCallback
from sb3_contrib.common.maskable.callbacks import MaskableEvalCallback

import rlcard
from rlcard.envs.uno import UnoEnv
from rlcard.agents.pettingzoo_agents import RandomAgentPettingZoo
from rlcard.utils import set_seed
from rlcard.models.uno_rule_models import UNORuleAgentV1

import numpy as np

import gymnasium as gym
from gymnasium import ActionWrapper, ObservationWrapper, RewardWrapper, Wrapper
from gymnasium.spaces import Box, Discrete, MultiDiscrete, Dict

# source: https://medium.com/@kaige.yang0110/how-to-test-ppo-on-pettingzoo-turn-based-game-56a2bb0c9b0b

import ray
from ray.rllib.algorithms.ppo import PPOConfig
from ray.rllib.policy.policy import Policy
from ray.rllib.models.preprocessors import get_preprocessor
from ray.rllib.env.wrappers.pettingzoo_env import PettingZooEnv
from gymnasium import spaces
import pandas as pd

env = rlcard.make('uno')
print()
#uno_env = Uno(env)
agent = RandomAgentPettingZoo(num_actions=env.num_actions)
env.set_agents([agent for agent in range(env.num_players)])
uno_rule = UNORuleAgentV1()

single_agent_observation_space = np.zeros(shape=(7, 4, 15))

single_agent_action_space = spaces.Discrete(61)

episode_num = 1000

test_result = {}
test_result['episode'] = []
test_result['episode_reward'] = []
test_result['step_num'] = []
test_result['player_id'] = []
test_result['win'] = []

for episode in range(episode_num):
    print(episode)
    step_num = 0
    episode_reward = 0
    done_flag = False 
    obs, current_player = env.reset()
    print(obs)
    #current_player = list(obs.keys())[0]
    print("Current Player:")
    print(current_player)
    while not done_flag:
        #obs = process.transform(obs[current_player])
        action = uno_rule.step(obs)
        print(f"Action Is: {action}")
        #action = {current_player: action}
        obs, current_player = env.step(action, raw_action=True)
        reward = env.get_payoffs()
        #current_player = list(obs.keys())[0]
        done_flag = env.is_over()
        step_num += 1
        episode_reward += reward[current_player]
    test_result['episode'].append(episode)
    test_result['episode_reward'].append(episode_reward)
    test_result['step_num'].append(step_num)
    test_result['player_id'].append(current_player)
    if (episode_reward == 1):
        test_result['win'].append("Win")
    else:
        test_result['win'].append("Loss")
        # (optional)
        # if step_num >= max_step_num:
        #     done_flag = True
test_df = pd.DataFrame.from_dict(test_result)
print(test_df)
test_df.to_csv(r'C:\Users\emcca\ECE595RL\project\ECE59500-Final-Project\test_results\test_df.csv', index=False)




