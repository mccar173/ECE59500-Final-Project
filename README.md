# ECE59500-Final-Project
This repository hosts the entirety of the ECE 59500 project done by Evelyn McCarthy, Vea Iyer, and Becca Horwatt. This project looked into applying three separate reinforcement learning algorithms onto two card games: UNO and No-Limit Texas Hold'em. The use of this repository requires the RLCard library to generate the card game environments. 

# PPO
The PPO agent can be run in the "ppo.py" file. This file requires the use of the Stable Baseline 3 PPO library.
The file will run both Poker and Uno, each evaluated with both 2 players and 3 players. It will also run equivalent games for having just random agents playing using the RL Card library. At the end of running the 3 player game, a graph will be generated to compare the average win rate and average reward of each algorithm for both 2 player and 3 player games. Additionally, TensorBoards are generated for each algorithm that show the training values over time, such as the entropy loss, policy gradient loss, and overall loss of each algorithm for both 2 and 3 players.

# Monte Carlo
First Visit Monte Carlo can be run using "monte_carlo_uno_two.py" for Uno with 2 players, "monte_carlo_uno_three.py" for Uno with 3 players, "monte_carlo_poker_two.py" No-Limit Texas Hold'em Poker with 2 players, and "monte_carlo_poker_three.py" for Poker with 3 players. This file requires the RLCard environment to be installed. After running the graph, a graph is generated that shows the return MSE, win rate, Q-value update, and evaluation profit per hand over all training hands. Additionally, the average reward and final win rate across all games is output at the end.
