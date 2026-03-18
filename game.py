import pygame
import sys
import random
import numpy as np


pygame.init()

# Constants
WINDOW_WIDTH = 800
WINDOW_HEIGHT = 600
PADDLE_WIDTH = 15
PADDLE_HEIGHT = 90
BALL_SIZE = 15
FPS = 60

# Colors
WHITE = (255, 255, 255)
BLACK = (0, 0, 0)
GRAY = (200, 200, 200)
GREEN = (0, 255, 0)
YELLOW = (255, 255, 0)
RED = (255, 0, 0)
BLUE = (100, 149, 237)

# Paddle speeds
PADDLE_SPEED = 7
AI_SPEED = 8
WINNING_SCORE = 10


def preprocess(frame: np.ndarray) -> np.ndarray:
    """
        Preprocess 210x160x3 uint8 frame into 6400 (80x80) 1D float vector.
    """
    frame = frame[35:195] # crop
    frame = frame[::2,::2,0] # downsample by factor of 2
    frame[frame == 144] = 0 # erase background
    frame[frame == 109] = 0 # erase background
    frame[frame != 0] = 1 # set paddles and ball to 1
    return frame.astype(np.float).ravel()


class Paddle:
    def __init__(self, x, y):
        self.rect = pygame.Rect(x, y, PADDLE_WIDTH, PADDLE_HEIGHT)
        self.speed = 0

    def move(self, action=None):
        self.rect.y += self.speed
        if self.rect.top < 0:
            self.rect.top = 0
        if self.rect.bottom > WINDOW_HEIGHT:
            self.rect.bottom = WINDOW_HEIGHT

    def draw(self, screen):
        pygame.draw.rect(screen, WHITE, self.rect)


class Ball:
    def __init__(self):
        self.rect = pygame.Rect(
            WINDOW_WIDTH // 2, WINDOW_HEIGHT // 2, BALL_SIZE, BALL_SIZE
        )
        self.speed_x = 5
        self.speed_y = 5

    def move(self):
        self.rect.x += self.speed_x
        self.rect.y += self.speed_y
        if self.rect.top <= 0 or self.rect.bottom >= WINDOW_HEIGHT:
            self.speed_y *= -1

    def draw(self, screen):
        pygame.draw.ellipse(screen, WHITE, self.rect)

    def reset(self):
        self.rect.center = (WINDOW_WIDTH // 2, WINDOW_HEIGHT // 2)
        self.speed_x *= -1
        self.speed_y = 5


def show_menu(screen):
    """
    Difficulty menu shown before training starts.
    Returns chosen difficulty string or None if quit.
    """
    font_title = pygame.font.Font(None, 72)
    font_option = pygame.font.Font(None, 48)
    font_hint = pygame.font.Font(None, 30)
    clock = pygame.time.Clock()

    # CHANGE: Added beginner option at the top
    difficulties = [
        ('beginner',   BLUE,   '🔵 Beginner     — Learn the basics'),
        ('easy',       GREEN,  '🟢 Easy         — Getting started'),
        ('medium',     YELLOW, '🟡 Medium        — Getting tougher'),
        ('hard',       RED,    '🔴 Hard          — Real challenge'),
        ('impossible', WHITE,  '⚫ Impossible    — Master level'),
    ]

    selected = 0

    while True:
        screen.fill(BLACK)

        title = font_title.render("PING PONG AI", True, WHITE)
        subtitle = font_option.render("Select Starting Difficulty", True, GRAY)
        screen.blit(title, (WINDOW_WIDTH // 2 - title.get_width() // 2, 40))
        screen.blit(subtitle, (WINDOW_WIDTH // 2 - subtitle.get_width() // 2, 110))

        for i, (diff, color, label) in enumerate(difficulties):
            y = 180 + i * 65
            if i == selected:
                pygame.draw.rect(
                    screen, color,
                    (WINDOW_WIDTH // 2 - 250, y - 8, 500, 52),
                    border_radius=8
                )
                text = font_option.render(label, True, BLACK)
            else:
                text = font_option.render(label, True, color)
            screen.blit(text, (WINDOW_WIDTH // 2 - text.get_width() // 2, y))

        hint = font_hint.render(
            "UP/DOWN to select   ENTER to confirm   ESC to quit",
            True, GRAY
        )
        # Tip for new users
        tip = font_hint.render(
            "💡 Tip: Start on Beginner — the AI will auto-advance!",
            True, GRAY
        )
        screen.blit(hint, (WINDOW_WIDTH // 2 - hint.get_width() // 2, 530))
        screen.blit(tip, (WINDOW_WIDTH // 2 - tip.get_width() // 2, 560))

        pygame.display.flip()
        clock.tick(30)

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit()
                sys.exit()
            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    pygame.quit()
                    sys.exit()
                elif event.key == pygame.K_UP:
                    selected = (selected - 1) % len(difficulties)
                elif event.key == pygame.K_DOWN:
                    selected = (selected + 1) % len(difficulties)
                elif event.key == pygame.K_RETURN:
                    return difficulties[selected][0]


class Game:
    def __init__(self, ai_difficulty='easy', show_menu=False):
        self.screen = pygame.display.set_mode((WINDOW_WIDTH, WINDOW_HEIGHT))
        pygame.display.set_caption("Ping Pong AI")
        self.clock = pygame.time.Clock()
        self.left_paddle = Paddle(30, WINDOW_HEIGHT // 2 - PADDLE_HEIGHT // 2)
        self.right_paddle = Paddle(
            WINDOW_WIDTH - 30 - PADDLE_WIDTH,
            WINDOW_HEIGHT // 2 - PADDLE_HEIGHT // 2
        )
        self.ball = Ball()
        self.left_score = 0
        self.right_score = 0
        self.font = pygame.font.Font(None, 74)
        self.small_font = pygame.font.Font(None, 36)
        self.ball_hit_this_contact = False
        self.current_streak = 0
        self.total_games = 0      # ADD: lifetime game counter
        self.games_at_diff = 0    # ADD: games at current difficulty

        # Show menu to pick difficulty if requested
        if show_menu:
            self.ai_difficulty = show_menu(self.screen)
            print(f"\nDifficulty selected: {self.ai_difficulty.upper()}\n")
        else:
            self.ai_difficulty = ai_difficulty

    def handle_events(self):
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                return False
            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    return False
        keys = pygame.key.get_pressed()
        if keys[pygame.K_UP]:
            self.right_paddle.speed = -PADDLE_SPEED
        elif keys[pygame.K_DOWN]:
            self.right_paddle.speed = PADDLE_SPEED
        else:
            self.right_paddle.speed = 0
        return True

    def ai_control(self):
        """AI with adjustable difficulty."""
        difficulties = {
            # Beginner: very slow, reacts rarely, huge tolerance
            # Gives the agent lots of time to learn basic hitting
            'beginner':   {'tolerance': 60, 'speed': 2,  'reaction_delay': 0.3},
            'easy':       {'tolerance': 20, 'speed': 5,  'reaction_delay': 0.7},
            'medium':     {'tolerance': 10, 'speed': 6,  'reaction_delay': 0.9},
            'hard':       {'tolerance': 5,  'speed': 7,  'reaction_delay': 0.95},
            'impossible': {'tolerance': 2,  'speed': 8,  'reaction_delay': 1.0},
        }
        settings = difficulties.get(self.ai_difficulty, difficulties['impossible'])
        target_y = self.ball.rect.centery
        paddle_center = self.left_paddle.rect.centery
        diff = target_y - paddle_center
        if random.random() < settings['reaction_delay']:
            if abs(diff) > settings['tolerance']:
                self.left_paddle.speed = (
                    settings['speed'] if diff > 0 else -settings['speed']
                )
            else:
                self.left_paddle.speed = 0
        else:
            self.left_paddle.speed = 0

    def update(self, action=None):
        self.ai_control()
        self.left_paddle.move()
        self.right_paddle.move()
        self.ball.move()

        if self.ball.rect.colliderect(self.left_paddle.rect):
            if self.ball.speed_x < 0:
                self.ball.speed_x *= -1
                hit_pos = (
                    (self.ball.rect.centery - self.left_paddle.rect.centery) /
                    (PADDLE_HEIGHT / 2)
                )
                self.ball.speed_y = hit_pos * 5

        if self.ball.rect.colliderect(self.right_paddle.rect):
            if self.ball.speed_x > 0:
                self.ball.speed_x *= -1
                hit_pos = (
                    (self.ball.rect.centery - self.right_paddle.rect.centery) /
                    (PADDLE_HEIGHT / 2)
                )
                self.ball.speed_y = hit_pos * 5

        if self.ball.rect.left <= 0:
            self.right_score += 1
            self.ball.reset()
            self.check_reset()

        if self.ball.rect.right >= WINDOW_WIDTH:
            self.left_score += 1
            self.ball.reset()
            self.check_reset()

    def check_reset(self):
        if self.left_score >= WINNING_SCORE or self.right_score >= WINNING_SCORE:
            self.left_score = 0
            self.right_score = 0

    def draw(self):
        self.screen.fill(BLACK)
        for i in range(0, WINDOW_HEIGHT, 20):
            pygame.draw.rect(
                self.screen, GRAY, (WINDOW_WIDTH // 2 - 2, i, 4, 10)
            )
        self.left_paddle.draw(self.screen)
        self.right_paddle.draw(self.screen)
        self.ball.draw(self.screen)

        # Scores
        left_text = self.font.render(str(self.left_score), True, WHITE)
        right_text = self.font.render(str(self.right_score), True, WHITE)
        self.screen.blit(left_text, (WINDOW_WIDTH // 4, 20))
        self.screen.blit(right_text, (3 * WINDOW_WIDTH // 4, 20))

        # CHANGE: Added beginner to difficulty colours
        diff_colors = {
            'beginner': BLUE,
            'easy':     GREEN,
            'medium':   YELLOW,
            'hard':     RED,
            'impossible': WHITE,
        }
        color = diff_colors.get(self.ai_difficulty, WHITE)

        # Top left — total games + games at difficulty
        games_text = self.small_font.render(
            f"Game: {self.total_games}  (this diff: {self.games_at_diff})",
            True, WHITE
        )
        self.screen.blit(games_text, (10, 10))

        # Bottom HUD — difficulty + streak
        hud = self.small_font.render(
            f"AI: {self.ai_difficulty.upper()} | "
            f"Streak: {self.current_streak} | ESC to quit",
            True, color
        )
        self.screen.blit(
            hud, (WINDOW_WIDTH // 2 - hud.get_width() // 2, WINDOW_HEIGHT - 40)
        )
        pygame.display.flip()

    def get_state(self):
        ball = self.ball
        right_paddle = self.right_paddle
        left_paddle = self.left_paddle

        # Predict where ball will be when it reaches the paddle
        if abs(ball.speed_x) > 0:
            time_to_reach = (
                right_paddle.rect.centerx - ball.rect.centerx
            ) / ball.speed_x
            predicted_y = ball.rect.centery + ball.speed_y * time_to_reach
            # Clamp to window
            predicted_y = max(0, min(WINDOW_HEIGHT, predicted_y))
        else:
            predicted_y = ball.rect.centery

        state = [
            ball.rect.centerx / WINDOW_WIDTH,       # ball x
            ball.rect.centery / WINDOW_HEIGHT,       # ball y
            ball.speed_x / 10,                       # ball x speed
            ball.speed_y / 10,                       # ball y speed
            right_paddle.rect.centery / WINDOW_HEIGHT,  # agent paddle y
            left_paddle.rect.centery / WINDOW_HEIGHT,   # opponent paddle y
            1 if ball.speed_x > 0 else 0,            # ball coming toward agent?
            predicted_y / WINDOW_HEIGHT,             # ADD: predicted ball y
        ]
        return np.array(state, dtype=np.float32)

    def reset(self):
        self.left_paddle.rect.y = WINDOW_HEIGHT // 2 - PADDLE_HEIGHT // 2
        self.right_paddle.rect.y = WINDOW_HEIGHT // 2 - PADDLE_HEIGHT // 2
        self.ball.rect.center = (WINDOW_WIDTH // 2, WINDOW_HEIGHT // 2)
        self.ball.speed_x = 5
        self.ball.speed_y = 5
        self.left_score = 0
        self.right_score = 0
        self.ball_hit_this_contact = False
        self.current_streak = 0
        # FIX: Increment counters on reset instead of relying on Agent.py
        self.total_games += 1
        self.games_at_diff += 1

    def reset_game(self):
        self.reset()

    def play_step(self, action, opponent_action=None):
        """
        Execute one game step.
        opponent_action: if provided, overrides ai_control() for left paddle.
        """
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit()
                sys.exit()
            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    pygame.quit()
                    sys.exit()

        if action[1] == 1:
            self.right_paddle.speed = -PADDLE_SPEED
        elif action[2] == 1:
            self.right_paddle.speed = PADDLE_SPEED
        else:
            self.right_paddle.speed = 0

        if opponent_action is not None:
            if opponent_action[1] == 1:
                self.left_paddle.speed = -PADDLE_SPEED
            elif opponent_action[2] == 1:
                self.left_paddle.speed = PADDLE_SPEED
            else:
                self.left_paddle.speed = 0
        else:
            self.ai_control()

        prev_paddle_y = self.right_paddle.rect.centery
        prev_ball_y = self.ball.rect.centery
        self.update()

        reward = 0
        done = False

        ball_y = self.ball.rect.centery
        paddle_y = self.right_paddle.rect.centery

        # Predicted y for intent reward
        if abs(self.ball.speed_x) > 0:
            time_to_reach = (
                self.right_paddle.rect.centerx - self.ball.rect.centerx
            ) / self.ball.speed_x
            predicted_y = self.ball.rect.centery + self.ball.speed_y * time_to_reach
            predicted_y = max(0, min(WINDOW_HEIGHT, predicted_y))
        else:
            predicted_y = ball_y

        # 1. Big reward for hitting the ball
        currently_touching = self.ball.rect.colliderect(self.right_paddle.rect)
        if currently_touching and not self.ball_hit_this_contact:
            self.ball_hit_this_contact = True
            reward += 10
        elif not currently_touching:
            self.ball_hit_this_contact = False

        # 2. Small shaping — reward moving closer, penalise moving away
        prev_distance = abs(prev_ball_y - prev_paddle_y)
        curr_distance = abs(ball_y - paddle_y)
        if curr_distance < prev_distance:
            reward += 0.1
        else:
            reward -= 0.1

        # 3. Intent reward — be in position BEFORE ball arrives
        # Only when ball is coming toward agent
        if self.ball.speed_x > 0:
            position_error = abs(paddle_y - predicted_y) / WINDOW_HEIGHT
            reward += (1.0 - position_error) * 0.2

        # 4. Big punishment for missing, big reward for scoring
        if self.ball.rect.right >= WINDOW_WIDTH:
            reward -= 10
            done = True
            self.current_streak = 0

        if self.ball.rect.left <= 0:
            reward += 10
            self.current_streak += 1
            done = True

        self.draw()
        self.clock.tick(FPS)

        return reward, done, self.right_score

    def play(self, action):
        self.update(action)
        reward = 0
        if self.left_score > 0:
            reward += 1
            self.left_score = 0
        if self.right_score > 0:
            reward -= 1
            self.right_score = 0
        return reward

    def run(self):
        running = True
        while running:
            running = self.handle_events()
            self.update()
            self.draw()
            self.clock.tick(FPS)
        pygame.quit()
        sys.exit()


if __name__ == "__main__":
    screen = pygame.display.set_mode((WINDOW_WIDTH, WINDOW_HEIGHT))
    difficulty = show_menu(screen)
    game = Game(ai_difficulty=difficulty)
    game.run()
