import argparse
import torch
import random
import numpy as np
from collections import deque
from game import SnakeGameAI, Direction, Point
from model import Linear_QNet, QTrainer
from helper import plot

MAX_MEMORY = 100_000
BATCH_SIZE = 1000
LR = 0.001

class Agent:

    def __init__(self, use_target=False, target_update_freq=10, detach_bootstrap=False, epsilon_floor=0):
        self.n_games = 0
        self.epsilon = 0 # randomness
        self.epsilon_floor = epsilon_floor
        self.gamma = 0.9 # discount rate
        self.memory = deque(maxlen=MAX_MEMORY) # popleft()
        self.model = Linear_QNet(11, 256, 3)
        self.use_target = use_target
        self.target_update_freq = target_update_freq
        self.trainer = QTrainer(self.model, lr=LR, gamma=self.gamma, use_target=use_target, detach_bootstrap=detach_bootstrap)


    def get_state(self, game):
        head = game.snake[0]
        point_l = Point(head.x - 20, head.y)
        point_r = Point(head.x + 20, head.y)
        point_u = Point(head.x, head.y - 20)
        point_d = Point(head.x, head.y + 20)
        
        dir_l = game.direction == Direction.LEFT
        dir_r = game.direction == Direction.RIGHT
        dir_u = game.direction == Direction.UP
        dir_d = game.direction == Direction.DOWN

        state = [
            # Danger straight
            (dir_r and game.is_collision(point_r)) or 
            (dir_l and game.is_collision(point_l)) or 
            (dir_u and game.is_collision(point_u)) or 
            (dir_d and game.is_collision(point_d)),

            # Danger right
            (dir_u and game.is_collision(point_r)) or 
            (dir_d and game.is_collision(point_l)) or 
            (dir_l and game.is_collision(point_u)) or 
            (dir_r and game.is_collision(point_d)),

            # Danger left
            (dir_d and game.is_collision(point_r)) or 
            (dir_u and game.is_collision(point_l)) or 
            (dir_r and game.is_collision(point_u)) or 
            (dir_l and game.is_collision(point_d)),
            
            # Move direction
            dir_l,
            dir_r,
            dir_u,
            dir_d,
            
            # Food location 
            game.food.x < game.head.x,  # food left
            game.food.x > game.head.x,  # food right
            game.food.y < game.head.y,  # food up
            game.food.y > game.head.y  # food down
            ]

        return np.array(state, dtype=int)

    def remember(self, state, action, reward, next_state, done):
        self.memory.append((state, action, reward, next_state, done)) # popleft if MAX_MEMORY is reached

    def train_long_memory(self):
        if len(self.memory) > BATCH_SIZE:
            mini_sample = random.sample(self.memory, BATCH_SIZE) # list of tuples
        else:
            mini_sample = self.memory

        states, actions, rewards, next_states, dones = zip(*mini_sample)
        self.trainer.train_step(states, actions, rewards, next_states, dones)
        #for state, action, reward, nexrt_state, done in mini_sample:
        #    self.trainer.train_step(state, action, reward, next_state, done)

    def train_short_memory(self, state, action, reward, next_state, done):
        self.trainer.train_step(state, action, reward, next_state, done)

    def get_action(self, state):
        # random moves: tradeoff exploration / exploitation
        self.epsilon = max(self.epsilon_floor, 80 - self.n_games)
        final_move = [0,0,0]
        if random.randint(0, 200) < self.epsilon:
            move = random.randint(0, 2)
            final_move[move] = 1
        else:
            state0 = torch.tensor(state, dtype=torch.float)
            prediction = self.model(state0)
            move = torch.argmax(prediction).item()
            final_move[move] = 1

        return final_move


def train(speed=40, use_target=False, target_update_freq=10, headless=False, show_plot=True, max_games=None, detach_bootstrap=False, log_every=1, epsilon_floor=0):
    plot_scores = []
    plot_mean_scores = []
    total_score = 0
    record = 0
    agent = Agent(use_target=use_target, target_update_freq=target_update_freq, detach_bootstrap=detach_bootstrap, epsilon_floor=epsilon_floor)
    game = SnakeGameAI(speed=speed, headless=headless)
    while True:
        # get old state
        state_old = agent.get_state(game)

        # get move
        final_move = agent.get_action(state_old)

        # perform move and get new state
        reward, done, score = game.play_step(final_move)
        state_new = agent.get_state(game)

        # train short memory
        agent.train_short_memory(state_old, final_move, reward, state_new, done)

        # remember
        agent.remember(state_old, final_move, reward, state_new, done)

        if done:
            # train long memory, plot result
            game.reset()
            agent.n_games += 1
            agent.train_long_memory()

            if agent.use_target and agent.n_games % agent.target_update_freq == 0:
                agent.trainer.sync_target()

            is_record = score > record
            if is_record:
                record = score
                agent.model.save()

            if agent.n_games % log_every == 0 or is_record:
                print('Game', agent.n_games, 'Score', score, 'Record:', record)

            plot_scores.append(score)
            total_score += score
            mean_score = total_score / agent.n_games
            plot_mean_scores.append(mean_score)
            if show_plot:
                plot(plot_scores, plot_mean_scores)

            if max_games is not None and agent.n_games >= max_games:
                break

    print(f'Done. Games: {agent.n_games}, Record: {record}, Mean: {total_score / agent.n_games:.2f}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--speed', type=int, default=40, help='Game tick rate (FPS). Higher = faster training. Ignored under --headless.')
    parser.add_argument('--target', action='store_true', help='Use a target network for the Bellman bootstrap.')
    parser.add_argument('--target-update-freq', type=int, default=10, help='Games between target-network hard syncs (only used with --target).')
    parser.add_argument('--headless', action='store_true', help='Suppress the game window and FPS cap. Use --no-plot to also hide the training plot.')
    parser.add_argument('--no-plot', action='store_true', help='Suppress the matplotlib training plot.')
    parser.add_argument('--max-games', type=int, default=None, help='Stop training after this many games. Default: run forever.')
    parser.add_argument('--detach-bootstrap', action='store_true', help='Detach the bootstrap from the autograd graph (semi-gradient Q-learning). No effect when --target is on, since the target network is already detached. Default: residual gradient.')
    parser.add_argument('--log-every', type=int, default=1, help='Print per-game status every N games. Record-setting games are always printed. Default: every game.')
    parser.add_argument('--epsilon-floor', type=int, default=0, help='Minimum value of epsilon so exploration never fully stops. Random-move probability is roughly N/201 (e.g. 5 = ~2.5%%, 20 = ~10%%). Default 0 preserves the original schedule.')
    args = parser.parse_args()
    train(
        speed=args.speed,
        use_target=args.target,
        target_update_freq=args.target_update_freq,
        headless=args.headless,
        show_plot=not args.no_plot,
        max_games=args.max_games,
        detach_bootstrap=args.detach_bootstrap,
        log_every=args.log_every,
        epsilon_floor=args.epsilon_floor,
    )