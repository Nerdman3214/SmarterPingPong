"""
IMPROVED REINFORCEMENT LEARNING AGENT

Key improvements to beat the AI:
1. Dense reward shaping (continuous feedback)
2. Curriculum learning (start easy, get harder)
3. Better exploration strategy
4. Performance tracking
5. Frame stacking for velocity awareness
6. Guided exploration using predicted ball position
7. Priority replay for important experiences
8. LR scheduling
"""

import torch
import random
import numpy as np
import pygame
from collections import deque
from game import Game
from model import Linear_QNet, QTrainer, ImitationTrainer
from helper import plot

MAX_MEMORY  = 100_000
BATCH_SIZE  = 256
LR          = 0.001

DIFFICULTY_ORDER = ['easy', 'medium', 'hard', 'impossible']

diff_emoji = {
    'easy': '🟢', 'medium': '🟡',
    'hard': '🔴', 'impossible': '⚫'
}

STATE_SIZE  = 8 * 3   # 24
STACK_SIZE  = 3

IMITATION_GAMES = 30


class ImprovedAgent:
    def __init__(self):
        self.n_games     = 0
        self.epsilon     = 0
        self.gamma       = 0.99
        self.memory      = deque(maxlen=MAX_MEMORY)
        self.state_stack = deque(maxlen=STACK_SIZE)

        self.model  = Linear_QNet(STATE_SIZE, 256, 3)
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model.to(self.device)

        self.epsilon_min   = 0.05
        self.epsilon_decay = 0.9995

        self.trainer   = QTrainer(self.model, lr=LR, gamma=self.gamma)
        self.scheduler = torch.optim.lr_scheduler.StepLR(
            self.trainer.optimizer, step_size=500, gamma=0.5
        )

        self.current_difficulty = 'easy'
        self.recent_scores      = deque(maxlen=20)
        self.hits_this_game     = 0
        self.misses_this_game   = 0

        print(f"ImprovedAgent on device: {self.device}")
        print(f"Starting difficulty: {self.current_difficulty}")

    def get_state(self, game):
        raw = game.get_state()
        while len(self.state_stack) < STACK_SIZE:
            self.state_stack.append(raw)
        self.state_stack.append(raw)
        return np.concatenate(list(self.state_stack), axis=0)

    def reset_stack(self):
        self.state_stack.clear()

    def remember(self, state, action, reward, next_state, done, priority=False):
        times = 3 if priority else 1
        for _ in range(times):
            self.memory.append((state, action, reward, next_state, done))

    def train_long_memory(self):
        if len(self.memory) > BATCH_SIZE:
            mini_sample = random.sample(list(self.memory), BATCH_SIZE)
        else:
            mini_sample = list(self.memory)
        states, actions, rewards, next_states, dones = zip(*mini_sample)
        self.trainer.train_step(states, actions, rewards, next_states, dones)
        self.scheduler.step()

    def train_short_memory(self, state, action, reward, next_state, done):
        reps = 3 if abs(reward) >= 9 else 1
        for _ in range(reps):
            self.trainer.train_step(state, action, reward, next_state, done)

    def get_action(self, state, game=None):
        epsilon_value = max(
            self.epsilon_min, 1.0 * (self.epsilon_decay ** self.n_games)
        )
        self.epsilon = epsilon_value
        final_move   = [0, 0, 0]

        if random.random() < epsilon_value:
            if game is not None and random.random() < 0.7:
                ball_y   = game.ball.rect.centery
                paddle_y = game.right_paddle.rect.centery

                if game.ball.speed_x > 0 and abs(game.ball.speed_x) > 0:
                    time_to_reach = (
                        game.right_paddle.rect.centerx - game.ball.rect.centerx
                    ) / game.ball.speed_x
                    target_y = ball_y + game.ball.speed_y * time_to_reach
                    target_y = max(0, min(600, target_y))
                else:
                    target_y = ball_y

                if target_y > paddle_y + 10:
                    move = 2
                elif target_y < paddle_y - 10:
                    move = 1
                else:
                    move = 0
            else:
                move = random.randint(0, 2)
            final_move[move] = 1
        else:
            state0     = torch.as_tensor(state, dtype=torch.float).to(self.device)
            prediction = self.model(state0)
            move       = torch.argmax(prediction).item()
            final_move[move] = 1

        return final_move

    def advance_difficulty(self):
        """Manually advance to the next difficulty stage."""
        idx = DIFFICULTY_ORDER.index(self.current_difficulty)
        if idx < len(DIFFICULTY_ORDER) - 1:
            old = self.current_difficulty
            self.current_difficulty = DIFFICULTY_ORDER[idx + 1]
            self.recent_scores.clear()
            print(f"\n{'='*60}")
            print(f"  🎓 MANUAL ADVANCE: {old.upper()} → "
                  f"{self.current_difficulty.upper()}")
            print(f"{'='*60}\n")
        else:
            print("\n  ⚫ Already at max difficulty: IMPOSSIBLE\n")

    def lower_difficulty(self):
        """Manually go back to the previous difficulty stage."""
        idx = DIFFICULTY_ORDER.index(self.current_difficulty)
        if idx > 0:
            old = self.current_difficulty
            self.current_difficulty = DIFFICULTY_ORDER[idx - 1]
            self.recent_scores.clear()
            print(f"\n{'='*60}")
            print(f"  ⬇️  MANUAL LOWER: {old.upper()} → "
                  f"{self.current_difficulty.upper()}")
            print(f"{'='*60}\n")
        else:
            print("\n  🟢 Already at lowest difficulty: EASY\n")


def imitation_pretrain(agent, game, n_games=IMITATION_GAMES):
    imitation_trainer   = ImitationTrainer(agent.model, lr=LR)
    imitation_scheduler = torch.optim.lr_scheduler.StepLR(
        imitation_trainer.optimizer, step_size=10, gamma=0.8
    )

    print(f"\n{'='*60}")
    print(f"  📚 IMITATION PRE-TRAINING ({n_games} games)")
    print(f"  Teaching agent to anticipate ball position...")
    print(f"{'='*60}\n")

    total_loss  = 0
    total_steps = 0

    for game_num in range(n_games):
        done = False
        agent.reset_stack()
        game.reset()
        steps = 0

        while not done and steps < 2000:
            state    = agent.get_state(game)
            ball_y   = game.ball.rect.centery
            paddle_y = game.right_paddle.rect.centery

            if game.ball.speed_x > 0 and abs(game.ball.speed_x) > 0:
                time_to_reach = (
                    game.right_paddle.rect.centerx - game.ball.rect.centerx
                ) / game.ball.speed_x
                target_y = ball_y + game.ball.speed_y * time_to_reach
                target_y = max(0, min(600, target_y))
            else:
                target_y = ball_y

            if target_y < paddle_y - 10:
                teacher_action = 1
            elif target_y > paddle_y + 10:
                teacher_action = 2
            else:
                teacher_action = 0

            loss         = imitation_trainer.train_step(state, teacher_action)
            total_loss  += loss
            total_steps += 1

            action                 = [0, 0, 0]
            action[teacher_action] = 1
            _, done, _             = game.play_step(action)
            steps += 1

        imitation_scheduler.step()

        if (game_num + 1) % 10 == 0:
            avg_loss = total_loss / max(total_steps, 1)
            lr_now   = imitation_trainer.optimizer.param_groups[0]['lr']
            print(
                f"  Game {game_num + 1}/{n_games} "
                f"| Avg loss: {avg_loss:.4f} "
                f"| LR: {lr_now:.6f}"
            )

    print(f"\n  ✅ Pre-training done")
    agent.trainer.update_target_network()


def print_controls():
    print("\n" + "="*60)
    print("  🎮 KEYBOARD CONTROLS DURING TRAINING")
    print("="*60)
    print("  PAGE UP   → Advance to next difficulty")
    print("  PAGE DOWN → Go back to previous difficulty")
    print("  ESC       → Quit training")
    print("="*60 + "\n")


def train():
    plot_scores      = []
    plot_mean_scores = []
    total_score      = 0
    record           = 0
    agent            = ImprovedAgent()

    print("\n" + "="*60)
    print("IMPROVED AGENT — CURRICULUM LEARNING")
    print("="*60)
    print("  Difficulties: easy → medium → hard → impossible")
    print("="*60)

    game = Game(ai_difficulty=agent.current_difficulty)

    # Phase 1 — imitation pre-training
    imitation_pretrain(agent, game)
    print_controls()

    while True:
        # Handle manual difficulty controls
        for event in pygame.event.get():
            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_PAGEUP:
                    agent.advance_difficulty()
                    game.ai_difficulty = agent.current_difficulty
                    game.reset()
                elif event.key == pygame.K_PAGEDOWN:
                    agent.lower_difficulty()
                    game.ai_difficulty = agent.current_difficulty
                    game.reset()
                elif event.key == pygame.K_ESCAPE:
                    print("\n Training stopped.")
                    pygame.quit()
                    return

        game.ai_difficulty = agent.current_difficulty

        state_old  = agent.get_state(game)
        final_move = agent.get_action(state_old, game=game)

        reward, done, score = game.play_step(final_move)
        state_new           = agent.get_state(game)

        if reward >= 9:
            agent.hits_this_game += 1
        elif reward <= -9:
            agent.misses_this_game += 1

        priority = abs(reward) >= 9
        agent.train_short_memory(state_old, final_move, reward, state_new, done)
        agent.remember(state_old, final_move, reward, state_new, done,
                       priority=priority)

        if done:
            hits   = agent.hits_this_game
            misses = agent.misses_this_game
            agent.hits_this_game   = 0
            agent.misses_this_game = 0

            game.reset()
            agent.reset_stack()
            agent.n_games += 1
            agent.train_long_memory()
            agent.recent_scores.append(score)

            if score > record:
                record = score
                agent.model.save('best_improved.pth')

            avg              = sum(agent.recent_scores) / len(agent.recent_scores)
            hit_rate         = hits / max(hits + misses, 1) * 100
            scores_in_window = len(agent.recent_scores)

            print(
                f"Game {agent.n_games:4d} | "
                f"Score: {score:2d} | Record: {record:2d} | "
                f"Hits: {hits} Misses: {misses} ({hit_rate:.0f}%) | "
                f"ε: {agent.epsilon:.3f} | "
                f"Avg: {avg:.1f} ({scores_in_window}/20) | "
                f"{diff_emoji.get(agent.current_difficulty,'?')} "
                f"{agent.current_difficulty} "
                f"[PgUp↑ PgDn↓]"
            )

            plot_scores.append(score)
            total_score += score
            plot_mean_scores.append(total_score / agent.n_games)
            plot(plot_scores, plot_mean_scores)


if __name__ == '__main__':
    try:
        train()
    except KeyboardInterrupt:
        print("\n Training stopped by user.")
    finally:
        pygame.quit()
