import torch
import random
import numpy as np
import pygame
from collections import deque
from game import Game, show_menu
from model import Linear_QNet, QTrainer, ImitationTrainer
from helper import plot

MAX_MEMORY  = 100_000
BATCH_SIZE  = 256
LR          = 0.001

IMITATION_GAMES = 30

ADVANCE_SCORE = {
    'beginner': 5,
    'easy':     4,
    'medium':   6,
    'hard':     8,
}

DIFFICULTY_ORDER = ['beginner', 'easy', 'medium', 'hard', 'impossible']

SAVE_FILES = {
    'beginner':   'model/best_beginner.pth',
    'easy':       'model/best_easy.pth',
    'medium':     'model/best_medium.pth',
    'hard':       'model/best_hard.pth',
    'impossible': 'model/best_impossible.pth',
}

DIFF_COLOURS = {
    'beginner':   '🔵',
    'easy':       '🟢',
    'medium':     '🟡',
    'hard':       '🔴',
    'impossible': '⚫',
}

STATE_SIZE = 8 * 3   # 8 features × 3 stacked frames
STACK_SIZE = 3


class Agent:
    def __init__(self):
        self.n_games       = 0
        self.epsilon       = 0
        self.gamma         = 0.99
        self.memory        = deque(maxlen=MAX_MEMORY)
        self.state_stack   = deque(maxlen=STACK_SIZE)
        self.model         = Linear_QNet(STATE_SIZE, 256, 3)
        self.device        = torch.device(
            'cuda' if torch.cuda.is_available() else 'cpu'
        )
        self.model.to(self.device)
        self.epsilon_min   = 0.05
        self.epsilon_decay = 0.9995

        # ADD: Learning rate scheduler — starts fast, slows down over time
        self.trainer   = QTrainer(self.model, lr=LR, gamma=self.gamma)
        self.scheduler = torch.optim.lr_scheduler.StepLR(
            self.trainer.optimizer, step_size=500, gamma=0.5
        )

        # ADD: Track hits/misses per game for smarter logging
        self.hits_this_game   = 0
        self.misses_this_game = 0

        print(f"Using device: {self.device}")

    def get_state(self, game):
        raw = game.get_state()   # 8 features from game.py
        while len(self.state_stack) < STACK_SIZE:
            self.state_stack.append(raw)
        self.state_stack.append(raw)
        return np.concatenate(list(self.state_stack), axis=0)

    def reset_stack(self):
        self.state_stack.clear()

    def remember(self, state, action, reward, next_state, done, priority=False):
        # Priority replay — store important experiences 3×
        times = 3 if priority else 1
        for _ in range(times):
            self.memory.append((state, action, reward, next_state, done))

    def train_long_memory(self):
        if len(self.memory) > BATCH_SIZE:
            mini_sample = random.sample(list(self.memory), BATCH_SIZE)
        else:
            mini_sample = list(self.memory)
        states, actions, rewards, next_states, dones = zip(*mini_sample)
        loss = self.trainer.train_step(states, actions, rewards, next_states, dones)

        # ADD: Step LR scheduler every game
        self.scheduler.step()
        return loss

    def train_short_memory(self, state, action, reward, next_state, done):
        # ADD: Train more on important moments, once on normal moments
        # Avoids over-fitting neutral states
        reps = 3 if abs(reward) >= 9 else 1
        for _ in range(reps):
            self.trainer.train_step(state, action, reward, next_state, done)

    def get_action(self, state, game=None):
        """
        Guided exploration — smarter than pure random.

        Early training:  70% guided (follow ball), 30% random
        Late training:   model takes over fully
        """
        epsilon_value = max(
            self.epsilon_min, 1.0 * (self.epsilon_decay ** self.n_games)
        )
        self.epsilon = epsilon_value
        final_move   = [0, 0, 0]

        if random.random() < epsilon_value:
            if game is not None and random.random() < 0.7:
                # Guided — chase ball + consider predicted position
                ball_y      = game.ball.rect.centery
                paddle_y    = game.right_paddle.rect.centery

                # ADD: Use predicted_y from game state if ball coming toward us
                if game.ball.speed_x > 0 and abs(game.ball.speed_x) > 0:
                    time_to_reach = (
                        game.right_paddle.rect.centerx - game.ball.rect.centerx
                    ) / game.ball.speed_x
                    target_y = game.ball.rect.centery + \
                        game.ball.speed_y * time_to_reach
                    target_y = max(0, min(600, target_y))
                else:
                    target_y = ball_y

                if target_y > paddle_y + 10:
                    move = 2   # down
                elif target_y < paddle_y - 10:
                    move = 1   # up
                else:
                    move = 0   # stay
            else:
                move = random.randint(0, 2)
            final_move[move] = 1
        else:
            state0     = torch.as_tensor(state, dtype=torch.float).to(self.device)
            prediction = self.model(state0)
            move       = torch.argmax(prediction).item()
            final_move[move] = 1

        return final_move

    def save(self, difficulty):
        self.model.save(SAVE_FILES[difficulty].replace('model/', ''))
        print(f"  💾 Saved best model for [{difficulty.upper()}]")

    def load(self, difficulty, fallback=True):
        path = SAVE_FILES[difficulty]
        try:
            self.model.load_state_dict(
                torch.load(path, weights_only=True)
            )
            self.model.to(self.device)
            # ADD: Sync target network after loading
            self.trainer.update_target_network()
            print(f"  📂 Loaded saved model for [{difficulty.upper()}]")
            return True
        except FileNotFoundError:
            if fallback:
                idx = DIFFICULTY_ORDER.index(difficulty)
                if idx > 0:
                    prev = DIFFICULTY_ORDER[idx - 1]
                    try:
                        self.model.load_state_dict(
                            torch.load(SAVE_FILES[prev], weights_only=True)
                        )
                        self.model.to(self.device)
                        self.trainer.update_target_network()
                        print(
                            f"  📂 No [{difficulty.upper()}] save — "
                            f"loaded [{prev.upper()}] as head start"
                        )
                        return True
                    except FileNotFoundError:
                        pass
            print(f"  🆕 Starting fresh on [{difficulty.upper()}]")
            return False


def imitation_pretrain(agent, game, n_games=IMITATION_GAMES):
    """
    Phase 1 — Supervised imitation learning.

    Watches the rule-based AI and copies it using CrossEntropyLoss.
    Uses predicted ball position — not just raw ball_y — so
    the agent learns to anticipate, not just react.
    """
    imitation_trainer = ImitationTrainer(agent.model, lr=LR)

    # ADD: Imitation LR scheduler — decay over pre-training too
    imitation_scheduler = torch.optim.lr_scheduler.StepLR(
        imitation_trainer.optimizer, step_size=10, gamma=0.8
    )

    print(f"\n{'='*60}")
    print(f"  📚 IMITATION PRE-TRAINING ({n_games} games)")
    print(f"  Watching rule-based AI — learning to anticipate ball...")
    print(f"{'='*60}\n")

    total_loss  = 0
    total_steps = 0

    for game_num in range(n_games):
        done = False
        agent.reset_stack()
        game.reset()
        steps = 0

        while not done and steps < 2000:
            state = agent.get_state(game)

            ball_y   = game.ball.rect.centery
            paddle_y = game.right_paddle.rect.centery

            # ADD: Teacher uses predicted position — teaches anticipation
            if game.ball.speed_x > 0 and abs(game.ball.speed_x) > 0:
                time_to_reach = (
                    game.right_paddle.rect.centerx - game.ball.rect.centerx
                ) / game.ball.speed_x
                target_y = ball_y + game.ball.speed_y * time_to_reach
                target_y = max(0, min(600, target_y))
            else:
                target_y = ball_y

            if target_y < paddle_y - 10:
                teacher_action = 1   # up
            elif target_y > paddle_y + 10:
                teacher_action = 2   # down
            else:
                teacher_action = 0   # stay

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
                f"  Imitation game {game_num + 1}/{n_games} "
                f"| Avg loss: {avg_loss:.4f} "
                f"| LR: {lr_now:.6f}"
            )

    print(f"\n  ✅ Pre-training done — agent anticipates ball position")
    print(f"  Starting RL training...\n")
    agent.trainer.update_target_network()


def print_status(difficulty, n_games, score, record, avg,
                 games_at_diff, hits, misses, epsilon):
    icon   = DIFF_COLOURS.get(difficulty, '?')
    target = ADVANCE_SCORE.get(difficulty, None)
    if target:
        progress    = min(1.0, avg / target)
        filled      = int(progress * 20)
        bar         = '█' * filled + '░' * (20 - filled)
        advance_str = f"| [{bar}] Avg: {avg:4.1f}/{target}"
    else:
        advance_str = "| 🏆 Max difficulty!"

    # ADD: Show hits, misses and epsilon so you can see learning progress
    hit_rate = hits / max(hits + misses, 1) * 100
    print(
        f"Game {n_games:4d} (diff: {games_at_diff:3d}) "
        f"{icon} {difficulty.upper():10s} "
        f"| Score: {score:2d} | Record: {record:2d} "
        f"| Hits: {hits} Misses: {misses} ({hit_rate:.0f}%) "
        f"| ε: {epsilon:.3f} "
        f"{advance_str}"
    )


def train():
    plot_scores      = []
    plot_mean_scores = []
    total_score      = 0
    record           = 0
    total_games_ever = 0
    agent            = Agent()

    pygame.init()
    screen              = pygame.display.set_mode((800, 600))
    starting_difficulty = show_menu(screen)

    game = Game(ai_difficulty=starting_difficulty)
    agent.load(starting_difficulty, fallback=False)

    # Phase 1 — imitation pre-training
    imitation_pretrain(agent, game)

    difficulty          = starting_difficulty
    recent_scores       = deque(maxlen=20)
    games_at_difficulty = 0

    print(f"\n{'='*60}")
    print(f"  {DIFF_COLOURS[difficulty]} Starting RL on: {difficulty.upper()}")
    print(f"  Progression path:")
    for d in DIFFICULTY_ORDER:
        target = ADVANCE_SCORE.get(d)
        arrow  = f"avg {target}+ over 20 games →" if target else "🏆 Final stage"
        print(f"    {DIFF_COLOURS[d]} {d.upper():10s}  {arrow}")
    print(f"{'='*60}\n")

    while True:
        state_old  = agent.get_state(game)
        final_move = agent.get_action(state_old, game=game)

        reward, done, score = game.play_step(final_move)
        state_new           = agent.get_state(game)

        # Track hits and misses for logging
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

            # Reset hit/miss counters for next game
            agent.hits_this_game   = 0
            agent.misses_this_game = 0

            game.reset()
            agent.reset_stack()
            agent.n_games        += 1
            total_games_ever     += 1
            games_at_difficulty  += 1
            agent.train_long_memory()
            recent_scores.append(score)

            if score > record:
                record = score
                agent.save(difficulty)
                print(f"  🏆 New record! Score: {score} "
                      f"(Game {total_games_ever} overall)")

            avg_recent = sum(recent_scores) / len(recent_scores)
            print_status(
                difficulty, total_games_ever, score,
                record, avg_recent, games_at_difficulty,
                hits, misses, agent.epsilon
            )

            plot_scores.append(score)
            total_score += score
            plot_mean_scores.append(total_score / total_games_ever)
            plot(plot_scores, plot_mean_scores)

            if (
                difficulty in ADVANCE_SCORE and
                len(recent_scores) == 20 and
                avg_recent >= ADVANCE_SCORE[difficulty]
            ):
                current_idx     = DIFFICULTY_ORDER.index(difficulty)
                next_difficulty = DIFFICULTY_ORDER[current_idx + 1]

                print(f"\n{'='*60}")
                print(
                    f"  🎓 ADVANCING: "
                    f"{DIFF_COLOURS[difficulty]} {difficulty.upper()} → "
                    f"{DIFF_COLOURS[next_difficulty]} {next_difficulty.upper()}"
                )
                print(f"  Total games played: {total_games_ever}")
                print(f"{'='*60}\n")

                agent.save(difficulty)
                difficulty          = next_difficulty
                game.ai_difficulty  = difficulty
                games_at_difficulty = 0
                recent_scores.clear()
                record = 0
                game.reset()
                agent.load(difficulty, fallback=True)


if __name__ == '__main__':
    try:
        train()
    except KeyboardInterrupt:
        print("\n Training stopped by user.")
    finally:
        pygame.quit()