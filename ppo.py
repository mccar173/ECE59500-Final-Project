#sources: https://gymnasium.farama.org/tutorials/gymnasium_basics/implementing_custom_wrappers/
# PPO algorithm example: https://sb3-contrib.readthedocs.io/en/master/modules/ppo_mask.html#example

from sb3_contrib import MaskablePPO
from sb3_contrib.common.envs import InvalidActionEnvDiscrete
from sb3_contrib.common.maskable.evaluation import evaluate_policy
from sb3_contrib.common.maskable.utils import get_action_masks
# This is a drop-in replacement for EvalCallback
from sb3_contrib.common.maskable.callbacks import MaskableEvalCallback

import rlcard
from rlcard.agents import RandomAgent
from rlcard.utils import set_seed

import numpy as np

import gymnasium as gym
from gymnasium import ActionWrapper, ObservationWrapper, RewardWrapper, Wrapper
from gymnasium.spaces import Box, Discrete, MultiDiscrete, Dict

class Uno(gym.Env):
    def __init__(self, env):
        super().__init__()
        self.inner = env

        # needed for a gym environment
        self.observation_space = gym.spaces.Box(low=-np.inf, high=np.inf, shape=(2,), dtype=np.float32)
        self.action_space = gym.spaces.Discrete(61)

    
    def step(self, action):
        obs = self.inner.step(action)
        reward = self.inner.get_payoffs()
        truncated = False
        terminated = self.inner.is_over()
        info = {}
        return obs, reward, truncated, terminated, info
    
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        obs = self.inner.reset()
        info = {}
        return obs, info
    
# defining parameters for the environment
learning_rate = 0.01

base_env = rlcard.make('uno')
env = Uno(base_env)
model = MaskablePPO("MultiInputPolicy", env, learning_rate=learning_rate)

print(model.step(1))
#model.learn(5_000)


