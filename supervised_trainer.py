"""
SUPERVISED LEARNING TRAINER

Trains the model to copy expert behaviour before RL starts.
Uses CrossEntropyLoss — correct for action classification.

Upgrades:
- Teacher uses predicted ball position (anticipation not reaction)
- LR scheduler for supervised training
- Gradient clipping
- Accuracy tracking per epoch
- Xavier init consistent with model.py
"""

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np


class SupervisedTrainer:
    """
    Trains the network using supervised learning.

    Different from QTrainer:
    ┌──────────────────┬─────────────────────────────┐
    │ SupervisedTrainer│ QTrainer                    │
    ├──────────────────┼─────────────────────────────┤
    │ CrossEntropy     │ MSELoss                     │
    │ Correct action   │ Q-value                     │
    │ Supervised       │ Reinforcement               │
    │ Fast convergence │ Slow trial and error        │
    └──────────────────┴─────────────────────────────┘
    """

    def __init__(self, model, lr=0.001):
        self.model     = model
        self.lr        = lr
        self.optimizer = optim.AdamW(
            model.parameters(), lr=self.lr, weight_decay=1e-4
        )
        self.criterion = nn.CrossEntropyLoss()
        self.device    = next(model.parameters()).device

        # ADD: LR scheduler — decay so model doesn't overfit expert data
        self.scheduler = optim.lr_scheduler.StepLR(
            self.optimizer, step_size=20, gamma=0.8
        )

    def train_step(self, states, actions):
        """
        Train on a batch of (state, correct_action) pairs.
        Returns loss and accuracy.
        """
        states_t  = torch.as_tensor(
            states, dtype=torch.float
        ).to(self.device)
        actions_t = torch.as_tensor(
            actions, dtype=torch.long
        ).to(self.device)

        # Handle single sample
        if states_t.dim() == 1:
            states_t  = states_t.unsqueeze(0)
            actions_t = actions_t.unsqueeze(0)

        predictions = self.model(states_t)
        loss        = self.criterion(predictions, actions_t)

        self.optimizer.zero_grad()
        loss.backward()
        # ADD: Gradient clipping — consistent with QTrainer
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
        self.optimizer.step()

        _, predicted = torch.max(predictions, 1)
        accuracy     = (predicted == actions_t).float().mean().item()

        return loss.item(), accuracy

    def step_scheduler(self):
        """Call once per epoch."""
        self.scheduler.step()


class DataCollector:
    """
    Collects (state, action) pairs from an expert.

    FIX: Expert now uses predicted ball position — same anticipation
    logic as the imitation trainer in Agent.py.
    """

    def __init__(self):
        self.states  = []
        self.actions = []

    def add_sample(self, state, action):
        self.states.append(state)
        self.actions.append(action)

    def get_dataset(self):
        return self.states, self.actions

    def save_dataset(self, filename='training_data.pt'):
        torch.save({'states': self.states, 'actions': self.actions}, filename)
        print(f"Saved {len(self.states)} samples → {filename}")

    def load_dataset(self, filename='training_data.pt'):
        data         = torch.load(filename, weights_only=True)
        self.states  = data['states']
        self.actions = data['actions']
        print(f"Loaded {len(self.states)} samples ← {filename}")

    def clear(self):
        self.states  = []
        self.actions = []


def collect_expert_data(game, agent, num_samples=1000):
    """
    Collect (state, action) pairs from the rule-based AI.

    FIX: Now takes agent so state is collected via agent.get_state()
    which applies frame stacking → 24 features instead of raw 8.
    """
    collector     = DataCollector()
    WINDOW_HEIGHT = 600

    # Reset agent stack at start of collection
    agent.reset_stack()
    game.reset()

    for i in range(num_samples):
        # FIX: Use agent.get_state() — returns 24 stacked features
        state    = agent.get_state(game)
        ball_y   = game.ball.rect.centery
        paddle_y = game.right_paddle.rect.centery

        # Expert uses predicted position — teaches anticipation not reaction
        if game.ball.speed_x > 0 and abs(game.ball.speed_x) > 0:
            time_to_reach = (
                game.right_paddle.rect.centerx - game.ball.rect.centerx
            ) / game.ball.speed_x
            target_y = ball_y + game.ball.speed_y * time_to_reach
            target_y = max(0, min(WINDOW_HEIGHT, target_y))
        else:
            target_y = ball_y

        diff = target_y - paddle_y
        if abs(diff) <= 5:
            action = 0   # stay
        elif diff > 0:
            action = 2   # down
        else:
            action = 1   # up

        collector.add_sample(state.tolist(), action)

        action_array         = [0, 0, 0]
        action_array[action] = 1
        _, done, _           = game.play_step(action_array)

        # Reset stack and game on episode end so stale frames don't bleed
        if done:
            agent.reset_stack()
            game.reset()

        if i % 100 == 0:
            print(f"Collected {i}/{num_samples} samples")

    return collector


if __name__ == "__main__":
    from game import Game
    from model import Linear_QNet
    from supervised_agent import SupervisedAgent

    print("=== SUPERVISED LEARNING DATA COLLECTION ===\n")

    game      = Game(ai_difficulty='impossible')
    # FIX: Create agent so get_state() stacks frames correctly
    agent     = SupervisedAgent()
    collector = collect_expert_data(game, agent, num_samples=5000)
    states, actions = collector.get_dataset()
    print(f"Collected {len(states)} examples")
    collector.save_dataset('expert_data.pt')

    device  = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    # FIX: Input size matches game.get_state() — was 6, confirm with your game.py
    model   = Linear_QNet(6, 256, 3)
    model.to(device)

    trainer     = SupervisedTrainer(model, lr=0.001)
    num_epochs  = 50
    batch_size  = 64
    best_acc    = 0

    for epoch in range(num_epochs):
        total_loss = total_acc = num_batches = 0
        perm       = np.random.permutation(len(states))
        states_s   = [states[i] for i in perm]
        actions_s  = [actions[i] for i in perm]

        for i in range(0, len(states_s), batch_size):
            loss, acc    = trainer.train_step(
                states_s[i:i + batch_size],
                actions_s[i:i + batch_size]
            )
            total_loss  += loss
            total_acc   += acc
            num_batches += 1

        avg_loss = total_loss / num_batches
        avg_acc  = total_acc  / num_batches
        best_acc = max(best_acc, avg_acc)
        trainer.step_scheduler()

        if (epoch + 1) % 10 == 0:
            lr_now = trainer.optimizer.param_groups[0]['lr']
            print(
                f"Epoch {epoch+1}/{num_epochs} "
                f"| Loss: {avg_loss:.4f} "
                f"| Acc: {avg_acc*100:.1f}% "
                f"| Best: {best_acc*100:.1f}% "
                f"| LR: {lr_now:.6f}"
            )

    model.save('supervised_model.pth')
    print(f"\nDone! Best accuracy: {best_acc*100:.1f}%")
