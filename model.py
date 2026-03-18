"""
NEURAL NETWORK MODEL

This model works for BOTH Supervised Learning AND Reinforcement Learning!

The same architecture can be used because both approaches need:
- Input: Game state (8 features × 3 stacked frames = 24)
- Output: Action values/probabilities (3 actions)

The difference is in HOW we train it:
- Supervised: Compare output to correct label (imitation phase)
- Reinforcement: Use Q-values and rewards (RL phase)
"""

import os
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F


class Linear_QNet(nn.Module):
    """
    Neural Network for Ping Pong AI

    Architecture:
    - Input layer:   24 neurons (8 features × 3 stacked frames)
    - Hidden layer1: 256 neurons
    - Hidden layer2: 256 neurons
    - Output layer:  3 neurons (stay, up, down)
    """

    def __init__(self, input_size, hidden_size, output_size):
        super().__init__()
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.fc2 = nn.Linear(hidden_size, hidden_size)
        self.fc3 = nn.Linear(hidden_size, output_size)

        # Warm start — smarter weights from the beginning
        nn.init.xavier_uniform_(self.fc1.weight)
        nn.init.xavier_uniform_(self.fc2.weight)
        nn.init.xavier_uniform_(self.fc3.weight)
        nn.init.zeros_(self.fc1.bias)
        nn.init.zeros_(self.fc2.bias)
        nn.init.zeros_(self.fc3.bias)

    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = self.fc3(x)
        return x

    def save(self, file_name='model.pth'):
        model_folder_path = './model'
        if not os.path.exists(model_folder_path):
            os.makedirs(model_folder_path)
        file_name = os.path.join(model_folder_path, file_name)
        torch.save(self.state_dict(), file_name)


class ImitationTrainer:
    """
    SUPERVISED LEARNING TRAINER (Imitation Phase)

    Trains the model to copy the rule-based AI BEFORE RL starts.

    How it differs from QTrainer:
    ┌─────────────────┬──────────────────────────────────┐
    │ ImitationTrainer│ QTrainer                         │
    ├─────────────────┼──────────────────────────────────┤
    │ CrossEntropy    │ MSELoss                          │
    │ Correct action  │ Q-value (estimated reward)       │
    │ Supervised      │ Reinforcement                    │
    │ Fast + simple   │ Slow + complex                   │
    └─────────────────┴──────────────────────────────────┘

    Result: Agent starts knowing "follow the ball"
    instead of 100 games of pure randomness.
    """

    def __init__(self, model, lr=0.001):
        self.model     = model
        self.device    = next(model.parameters()).device
        self.optimizer = optim.AdamW(model.parameters(), lr=lr)
        self.criterion = nn.CrossEntropyLoss()

    def train_step(self, state, correct_action):
        """
        Single supervised step.
        state:          numpy array of shape (input_size,)
        correct_action: int — 0=stay, 1=up, 2=down
        """
        state_t  = torch.as_tensor(
            state, dtype=torch.float
        ).unsqueeze(0).to(self.device)
        label_t  = torch.tensor(
            [correct_action], dtype=torch.long
        ).to(self.device)

        self.optimizer.zero_grad()
        output = self.model(state_t)
        loss   = self.criterion(output, label_t)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
        self.optimizer.step()

        return loss.item()


class QTrainer:
    """
    REINFORCEMENT LEARNING TRAINER (Q-Learning)

    Trains the model using rewards after imitation phase is done.

    KEY CONCEPTS:
    - Q-value:  Predicted future reward for taking an action
    - Bellman:  Q(s,a) = reward + gamma * max(Q(next_state))
    - Double DQN: main network selects, target network evaluates
                  → stops overestimating Q-values
    """

    def __init__(self, model, lr, gamma):
        self.lr    = lr
        self.gamma = gamma
        self.model = model
        self.device = next(model.parameters()).device

        input_size  = model.fc1.in_features
        hidden_size = model.fc1.out_features
        output_size = model.fc3.out_features

        # Target network — updated every 100 steps
        self.target_model = Linear_QNet(
            input_size, hidden_size, output_size
        ).to(self.device)
        self.target_model.load_state_dict(model.state_dict())
        self.target_model.eval()

        self.target_update_counter = 0
        self.target_update_freq    = 100

        self.optimizer = optim.AdamW(
            model.parameters(), lr=self.lr, weight_decay=1e-4
        )
        self.criterion = nn.MSELoss()

    def update_target_network(self):
        self.target_model.load_state_dict(self.model.state_dict())

    def train_step(self, state, action, reward, next_state, done):
        state      = torch.tensor(state,      dtype=torch.float).to(self.device)
        next_state = torch.tensor(next_state, dtype=torch.float).to(self.device)
        action     = torch.tensor(action,     dtype=torch.long).to(self.device)
        reward     = torch.tensor(reward,     dtype=torch.float).to(self.device)

        if len(state.shape) == 1:
            state      = torch.unsqueeze(state,      0)
            next_state = torch.unsqueeze(next_state, 0)
            action     = torch.unsqueeze(action,     0)
            reward     = torch.unsqueeze(reward,     0)
            done       = (done,)

        pred   = self.model(state)
        target = pred.clone()

        for idx in range(len(done)):
            Q_new = reward[idx]
            if not done[idx]:
                # Double DQN
                best_action = torch.argmax(self.model(next_state[idx]))
                Q_new = reward[idx] + self.gamma * \
                    self.target_model(next_state[idx])[best_action]
            target[idx][torch.argmax(action[idx]).item()] = Q_new

        self.optimizer.zero_grad()
        loss = self.criterion(pred, target)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
        self.optimizer.step()

        self.target_update_counter += 1
        if self.target_update_counter % self.target_update_freq == 0:
            self.update_target_network()

        return loss.item()


class BallTrajectoryLSTM(nn.Module):
    """Kept for reference — not used in current training."""

    def __init__(self, input_size=4, hidden_size=64, num_layers=2, pred_steps=5):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_layers  = num_layers
        self.pred_steps  = pred_steps
        self.lstm = nn.LSTM(
            input_size, hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=0.2
        )
        self.fc = nn.Linear(hidden_size, pred_steps * 2)

    def forward(self, x):
        lstm_out, _ = self.lstm(x)
        last_out     = lstm_out[:, -1, :]
        predictions  = self.fc(last_out)
        return predictions.view(-1, self.pred_steps, 2)
