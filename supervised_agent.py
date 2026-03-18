"""
SUPERVISED LEARNING AGENT

Learns from expert demonstrations instead of trial and error.
Much faster initial learning than pure RL.

Upgrades:
- Frame stacking (3 frames) for velocity awareness
- Expert uses predicted ball position
- LR scheduler during training
- Confidence display during play
- Consistent input size with rest of codebase
"""

import torch
import numpy as np
from collections import deque
from game import Game
from model import Linear_QNet
from supervised_trainer import SupervisedTrainer, collect_expert_data

# FIX: Was Linear_QNet(6, 1536, 3) — 1536 hidden is way too big for 6 inputs
# Now matches improvedAgent.py — 6 features × 3 frames = 18 inputs
# FIX: 8 features × 3 stacked frames = 24 (not 6 × 3 = 18)
STATE_SIZE = 8 * 3   # 24
STACK_SIZE = 3


class SupervisedAgent:
    """
    Agent that learns by watching the expert AI play.

    vs RL Agent:
    ✅ Learns faster (no random exploration phase)
    ✅ Starts with good behaviour immediately
    ❌ Limited to what the expert knows
    ❌ Can't discover novel strategies

    Best use: Pre-train then hand off to RL for refinement.
    """

    def __init__(self):
        # FIX: 18 inputs with frame stacking — not 6 raw features
        self.model       = Linear_QNet(STATE_SIZE, 256, 3)
        self.device      = torch.device(
            'cuda' if torch.cuda.is_available() else 'cpu'
        )
        self.model.to(self.device)
        self.trainer     = SupervisedTrainer(self.model, lr=0.001)
        self.state_stack = deque(maxlen=STACK_SIZE)
        print(f"SupervisedAgent on device: {self.device}")

    def get_state(self, game):
        raw = game.get_state()   # 6 raw features
        while len(self.state_stack) < STACK_SIZE:
            self.state_stack.append(raw)
        self.state_stack.append(raw)
        return np.concatenate(list(self.state_stack), axis=0)

    def reset_stack(self):
        self.state_stack.clear()

    def get_action(self, state):
        """
        Pure inference — no epsilon, no exploration.
        ADD: Returns confidence so you can monitor certainty.
        """
        state_t = torch.as_tensor(
            state, dtype=torch.float
        ).to(self.device)

        with torch.no_grad():
            logits      = self.model(state_t)
            probs       = torch.softmax(logits, dim=-1)
            action_idx  = torch.argmax(probs).item()
            confidence  = probs[action_idx].item()

        action        = [0, 0, 0]
        action[action_idx] = 1
        return action, confidence

    def train_from_expert(self, num_samples=10000, epochs=100, batch_size=128):
        print(f"\n{'='*60}")
        print("SUPERVISED LEARNING TRAINING")
        print(f"{'='*60}\n")

        # STEP 1: Collect data
        # FIX: Pass self so collector uses agent.get_state() (24 features)
        # instead of game.get_state() (8 raw features)
        print(f"Step 1: Collecting {num_samples} expert demonstrations...")
        game      = Game()
        collector = collect_expert_data(game, self, num_samples=num_samples)
        states, actions = collector.get_dataset()
        print(f"✓ Collected {len(states)} examples\n")

        # STEP 2: Train
        print(f"Step 2: Training for {epochs} epochs (batch={batch_size})...\n")
        best_accuracy = 0

        for epoch in range(epochs):
            total_loss = total_acc = num_batches = 0

            # Shuffle each epoch
            indices        = np.random.permutation(len(states))
            states_s       = [states[i] for i in indices]
            actions_s      = [actions[i] for i in indices]

            for i in range(0, len(states_s), batch_size):
                loss, acc    = self.trainer.train_step(
                    states_s[i:i + batch_size],
                    actions_s[i:i + batch_size]
                )
                total_loss  += loss
                total_acc   += acc
                num_batches += 1

            avg_loss = total_loss / num_batches
            avg_acc  = total_acc  / num_batches
            self.trainer.step_scheduler()

            if avg_acc > best_accuracy:
                best_accuracy = avg_acc
                self.model.save('best_supervised_model.pth')

            if (epoch + 1) % 10 == 0 or epoch == 0:
                lr_now = self.trainer.optimizer.param_groups[0]['lr']
                print(
                    f"Epoch {epoch+1:3d}/{epochs} "
                    f"| Loss: {avg_loss:7.4f} "
                    f"| Acc: {avg_acc*100:6.2f}% "
                    f"| Best: {best_accuracy*100:6.2f}% "
                    f"| LR: {lr_now:.6f}"
                )

        print(f"\n✓ Training complete! Best accuracy: {best_accuracy*100:.2f}%")

    def play_game(self, show_confidence=True):
        """
        Play one game using the trained model.
        ADD: Print avg confidence so you can see how certain the model is.
        """
        game        = Game()
        score       = 0
        frames      = 0
        confidences = []
        max_frames  = 1000

        self.reset_stack()

        while frames < max_frames:
            state               = self.get_state(game)
            action, confidence  = self.get_action(state)
            confidences.append(confidence)

            reward, done, current_score = game.play_step(action)
            score  = current_score
            frames += 1
            if done:
                break

        avg_conf = sum(confidences) / len(confidences) if confidences else 0
        if show_confidence:
            print(f"  Score: {score} | Frames: {frames} "
                  f"| Avg confidence: {avg_conf:.1%}")
        return score


def train_supervised_agent():
    agent = SupervisedAgent()
    agent.train_from_expert(
        num_samples=10000,
        epochs=100,
        batch_size=128
    )
    print("\nTesting trained agent (5 games)...")
    scores = [agent.play_game() for _ in range(5)]
    print(f"\nAvg score: {sum(scores)/len(scores):.1f}")


if __name__ == '__main__':
    train_supervised_agent()
