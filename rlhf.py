"""
RLHF Module — Reward model learns from human feedback.

Upgrades:
- Xavier initialization on RewardModel
- Gradient clipping in trainer
- Soft target network update (polyak averaging)
- Normalized reward output
- Smarter feedback weighting — recent feedback matters more
"""

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import pickle
from collections import deque
from datetime import datetime
import os


class RewardModel(nn.Module):
    """
    Predicts how good a (state, action) pair is based on human feedback.

    FIX: Was using linear1/linear2 naming — now fc1/fc2/fc3 to match
    the rest of the codebase. Also added Xavier init and LayerNorm
    for more stable reward predictions.
    """

    def __init__(self, input_size=8, hidden_size=256, output_size=1):
        super().__init__()
        self.fc1   = nn.Linear(input_size, hidden_size)
        self.fc2   = nn.Linear(hidden_size, hidden_size)
        self.fc3   = nn.Linear(hidden_size, output_size)

        # ADD: LayerNorm stabilizes reward predictions
        self.norm1 = nn.LayerNorm(hidden_size)
        self.norm2 = nn.LayerNorm(hidden_size)

        # ADD: Xavier init — consistent with Linear_QNet
        nn.init.xavier_uniform_(self.fc1.weight)
        nn.init.xavier_uniform_(self.fc2.weight)
        nn.init.xavier_uniform_(self.fc3.weight)
        nn.init.zeros_(self.fc1.bias)
        nn.init.zeros_(self.fc2.bias)
        nn.init.zeros_(self.fc3.bias)

        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.to(self.device)

    def forward(self, x):
        x = torch.relu(self.norm1(self.fc1(x)))
        x = torch.relu(self.norm2(self.fc2(x)))
        x = self.fc3(x)
        return x


class HumanFeedbackCollector:
    """
    Collects human feedback during gameplay.

    FIX: Added recency weighting — feedback given on recent actions
    is worth more than feedback on old actions.
    """

    def __init__(self, save_dir='./human_feedback'):
        self.feedback_buffer  = []
        self.save_dir         = save_dir
        os.makedirs(self.save_dir, exist_ok=True)
        self.current_trajectory = []
        self.feedback_queue     = deque(maxlen=20)

    def record_step(self, state, action, reward, done, next_state):
        self.current_trajectory.append((state, action, reward, done, next_state))

    def add_feedback(self, feedback, recent_steps=5):
        feedback_map  = {'good': 1.0, 'bad': -1.0, 'neutral': 0.0}
        feedback_value = feedback_map.get(feedback, 0.0)

        if len(self.current_trajectory) > 0:
            start_idx = max(0, len(self.current_trajectory) - recent_steps)
            total     = len(self.current_trajectory) - start_idx

            for rank, i in enumerate(range(start_idx, len(self.current_trajectory))):
                step = self.current_trajectory[i]
                # ADD: Recency weight — most recent step gets full weight
                recency_weight = (rank + 1) / total
                self.feedback_buffer.append(
                    (step[0], step[1], feedback_value * recency_weight)
                )

            last_step = self.current_trajectory[-1]
            self.feedback_queue.append(
                (last_step[0], last_step[1], feedback_value)
            )

    def end_trajectory(self):
        self.current_trajectory = []

    def save_feedback(self, filename=None):
        if filename is None:
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            filename  = f'human_feedback_{timestamp}.pkl'
        filepath = os.path.join(self.save_dir, filename)
        with open(filepath, 'wb') as f:
            pickle.dump(self.feedback_buffer, f)
        print(f"Saved {len(self.feedback_buffer)} entries → {filepath}")
        return filepath

    def load_feedback(self, filepath):
        filepath = os.path.join(self.save_dir, filepath)
        with open(filepath, 'rb') as f:
            self.feedback_buffer = pickle.load(f)
        print(f"Loaded {len(self.feedback_buffer)} entries ← {filepath}")
        return self.feedback_buffer

    def get_dataset(self):
        if len(self.feedback_buffer) == 0:
            return None, None, None
        states  = np.array([e[0] for e in self.feedback_buffer])
        actions = np.array([e[1] for e in self.feedback_buffer])
        rewards = np.array([e[2] for e in self.feedback_buffer])
        return states, actions, rewards


class RewardModelTrainer:
    """
    Trains the reward model from human feedback.

    FIX: Added gradient clipping + LR scheduler so reward model
    doesn't overfit to small feedback datasets.
    """

    def __init__(self, model, lr=0.001):
        self.model     = model
        self.optimizer = optim.AdamW(
            model.parameters(), lr=lr, weight_decay=1e-4
        )
        self.criterion = nn.MSELoss()
        self.device    = model.device

        # ADD: LR scheduler for reward model training
        self.scheduler = optim.lr_scheduler.StepLR(
            self.optimizer, step_size=20, gamma=0.8
        )
        print(f"RewardModelTrainer ready: lr={lr}, device={self.device}")

    def train_step(self, states, actions, rewards):
        states_t  = torch.as_tensor(
            states, dtype=torch.float
        ).to(self.device)
        actions_t = torch.as_tensor(
            actions, dtype=torch.float
        ).unsqueeze(1).to(self.device)
        inputs    = torch.cat((states_t, actions_t), dim=1)
        targets   = torch.as_tensor(
            rewards, dtype=torch.float
        ).unsqueeze(1).to(self.device)

        predictions = self.model(inputs)
        loss        = self.criterion(predictions, targets)

        self.optimizer.zero_grad()
        loss.backward()
        # ADD: Gradient clipping — stops reward model exploding
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
        self.optimizer.step()

        return loss.item()

    def train(self, states, actions, rewards, epochs=100, batch_size=64):
        dataset_size = len(states)
        best_loss    = float('inf')
        num_batches  = max(1, dataset_size // batch_size)

        for epoch in range(epochs):
            perm      = np.random.permutation(dataset_size)
            states_s  = states[perm]
            actions_s = actions[perm]
            rewards_s = rewards[perm]

            epoch_loss = 0.0
            for i in range(0, dataset_size, batch_size):
                epoch_loss += self.train_step(
                    states_s[i:i + batch_size],
                    actions_s[i:i + batch_size],
                    rewards_s[i:i + batch_size]
                )

            avg_loss  = epoch_loss / num_batches
            best_loss = min(best_loss, avg_loss)
            self.scheduler.step()

            if epoch % 10 == 0:
                lr_now = self.optimizer.param_groups[0]['lr']
                print(
                    f'Epoch {epoch+1}/{epochs} '
                    f'| Loss: {avg_loss:.4f} '
                    f'| Best: {best_loss:.4f} '
                    f'| LR: {lr_now:.6f}'
                )

        return best_loss


class RLHFAgent:
    """
    RLHF Agent — blends environment reward with human feedback reward.

    FIX: Added soft target update (polyak averaging) so reward model
    transitions smoothly instead of jumping on each feedback batch.
    """

    def __init__(self, base_agent, use_reward_model=True):
        self.base_agent        = base_agent
        self.use_reward_model  = use_reward_model
        self.device            = base_agent.device

        # FIX: input_size = 24 state features + 1 action = 25
        # Was 7 — matched old 6-feature state + 1 action, now outdated
        self.reward_model   = RewardModel(
            input_size=25, hidden_size=128
        ).to(self.device)
        self.reward_trainer = RewardModelTrainer(self.reward_model, lr=0.001)

        self.target_reward_model = RewardModel(
            input_size=25, hidden_size=128
        ).to(self.device)
        self.target_reward_model.load_state_dict(self.reward_model.state_dict())
        self.target_reward_model.eval()

        self.feedback_collector   = HumanFeedbackCollector()
        self.human_reward_weight  = 0.3
        self.feedback_enabled     = False
        self.polyak_tau           = 0.005   # soft update rate

    def _soft_update_target(self):
        """
        Polyak averaging — target reward model slowly tracks main model.
        Smoother than hard copy every N steps.
        """
        for target_param, param in zip(
            self.target_reward_model.parameters(),
            self.reward_model.parameters()
        ):
            target_param.data.copy_(
                self.polyak_tau * param.data +
                (1.0 - self.polyak_tau) * target_param.data
            )

    def enable_feedback_mode(self):
        self.feedback_enabled = True
        print("Human feedback mode enabled.")

    def disable_feedback_mode(self):
        self.feedback_enabled = False
        print("Human feedback mode disabled.")

    def get_augmented_reward(self, state, action, env_reward):
        if self.use_reward_model:
            state_t  = torch.as_tensor(
                state, dtype=torch.float
            ).to(self.device)
            action_t = torch.tensor(
                [action], dtype=torch.float
            ).to(self.device)
            input_t  = torch.cat((state_t, action_t)).unsqueeze(0)

            with torch.no_grad():
                # ADD: Use target model for stable reward augmentation
                predicted_reward = self.target_reward_model(input_t).item()

            # ADD: Clip augmented reward so it can't dominate env reward
            predicted_reward = np.clip(predicted_reward, -10, 10)
            augmented = (
                (1 - self.human_reward_weight) * env_reward +
                self.human_reward_weight * predicted_reward
            )
            return augmented
        return env_reward

    def train_from_feedback(self, epochs=50, batch_size=32):
        states, actions, rewards = self.feedback_collector.get_dataset()
        if states is not None:
            self.reward_trainer.train(
                states, actions, rewards,
                epochs=epochs, batch_size=batch_size
            )
            # ADD: Soft update target after training
            self._soft_update_target()
            return True
        print("No feedback data available.")
        return False

    def save_reward_model(self, filename='reward_model.pth'):
        save_path = os.path.join('./model', filename)
        os.makedirs('./model', exist_ok=True)
        torch.save(self.reward_model.state_dict(), save_path)
        print(f"Reward model → {save_path}")

    def load_reward_model(self, filename='reward_model.pth'):
        load_path = os.path.join('./model', filename)
        self.reward_model.load_state_dict(
            torch.load(load_path, weights_only=True)
        )
        # ADD: Sync target on load
        self.target_reward_model.load_state_dict(self.reward_model.state_dict())
        self.reward_model.eval()
        self.target_reward_model.eval()
        print(f"Reward model ← {load_path}")

    def get_stats(self):
        states, actions, rewards = self.feedback_collector.get_dataset()
        num_feedback = len(self.feedback_collector.feedback_buffer)
        if rewards is not None:
            num_good    = int(np.sum(rewards > 0))
            num_bad     = int(np.sum(rewards < 0))
            num_neutral = int(np.sum(rewards == 0))
        else:
            num_good = num_bad = num_neutral = 0
        return {
            'total_feedback': num_feedback,
            'good':           num_good,
            'bad':            num_bad,
            'neutral':        num_neutral,
            'feedback_mode':  self.feedback_enabled,
            'reward_weight':  self.human_reward_weight,
        }


if __name__ == "__main__":
    print("RLHF Module for Ping Pong Agent")
    print("=" * 60)
    from Agent import Agent
    agent      = Agent()
    rlhf_agent = RLHFAgent(agent)
    print("\n✓ RLHF Agent initialized!")
    print(f"  Device: {rlhf_agent.device}")
    print(f"  Reward Model Parameters: "
          f"{sum(p.numel() for p in rlhf_agent.reward_model.parameters())}")
    print(f"  Stats: {rlhf_agent.get_stats()}")





