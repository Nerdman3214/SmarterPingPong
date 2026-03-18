"""
RLHF Training for Ping Pong
Vincent Granville style: efficient, minimal, universal.
"""

import pygame
import torch
from collections import deque
from Agent import Agent
from game import Game
from rlhf import RLHFAgent


class RLHFTrainer:
    """RLHF trainer - human feedback → better agent."""
    
    def __init__(self):
        self.base_agent = Agent()
        self.rlhf_agent = RLHFAgent(self.base_agent)
        self.game = Game()

        # Load pre-trained model if available
        try:
            self.base_agent.model.load_state_dict(
                torch.load('./model/best_model.pth', weights_only=True)
            )
            print("Loaded pre-trained model")
        except FileNotFoundError:
            print("Starting from scratch")

        self.games_played = 0
        self.total_score = 0
        self.high_score = 0

    def show_instructions(self):
        """Show human feedback controls."""
        print("\n" + "="*60)
        print("RLHF TRAINING - HUMAN FEEDBACK")
        print("="*60)
        print("\nControls:")
        print("  G - Mark as GOOD")
        print("  B - Mark as BAD")
        print("  N - Mark as NEUTRAL")
        print("  Q - Quit and save")
        print("  T - Train reward model")
        print("  S - Save feedback")
        print("\nTips:")
        print("  - Good: Well-timed hits, good positioning, scoring")
        print("  - Bad: Missed ball, bad positioning, weak hits")
        print("  - Feedback applies to last 5 actions")
        print("="*60 + "\n")

    def collect_feedback_phase(self, num_games=100):
        """Phase 1: Collect human feedback."""
        print(f"\n>>> Phase 1: Collecting feedback ({num_games} games)")
        self.rlhf_agent.enable_feedback_mode()
        self.show_instructions()

        games_done = 0

        while games_done < num_games:
            state = self.base_agent.get_state(self.game)
            action = self.base_agent.get_action(state)

            reward, done, score = self.game.play_step(action)
            next_state = self.base_agent.get_state(self.game)

            # Record step
            self.rlhf_agent.feedback_collector.record_step(
                state, action, reward, done, next_state
            )

            # Handle keyboard feedback
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    return self._quit_handler()

                if event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_g:
                        self.rlhf_agent.feedback_collector.add_feedback(
                            'good', recent_steps=5
                        )
                    elif event.key == pygame.K_b:
                        self.rlhf_agent.feedback_collector.add_feedback(
                            'bad', recent_steps=5
                        )
                    elif event.key == pygame.K_n:
                        self.rlhf_agent.feedback_collector.add_feedback(
                            'neutral', recent_steps=3
                        )
                    elif event.key == pygame.K_s:
                        self.rlhf_agent.feedback_collector.save_feedback()
                    elif event.key == pygame.K_t:
                        self._train_reward_model()
                    elif event.key == pygame.K_q:
                        return self._quit_handler()

            # Render game so you can watch
            self.game.draw()
            self.game.clock.tick(60)

            if done:
                games_done += 1
                self.games_played += 1
                self.total_score += score
                self.high_score = max(self.high_score, score)

                # Progress update
                stats = self.rlhf_agent.get_stats()
                print(f"Game {games_done}/{num_games} | "
                      f"Score: {score} | High: {self.high_score}")
                print(f"Feedback: +{stats['good']} -{stats['bad']} "
                      f"~{stats['neutral']} = {stats['total_feedback']}")

                self.rlhf_agent.feedback_collector.end_trajectory()
                self.game.reset_game()

        stats = self.rlhf_agent.get_stats()
        print(f"\n✓ Collected {stats['total_feedback']} feedback samples")
        return True

    def _train_reward_model(self):
        """Train reward model from feedback."""
        print("\n>>> Training reward model...")
        success = self.rlhf_agent.train_from_feedback(
            epochs=50, batch_size=32
        )

        if success:
            self.rlhf_agent.save_reward_model()
            self.rlhf_agent.use_reward_model = True
            print("✓ Reward model active!")
        return success

    def fine_tune_with_rlhf(self, num_games=50):
        """Phase 2: Fine-tune with RLHF rewards."""
        print(f"\n>>> Phase 2: Fine-tuning ({num_games} games)")

        if not self.rlhf_agent.use_reward_model:
            print("Training reward model first...")
            self._train_reward_model()

        games_done = 0
        scores = deque(maxlen=100)

        while games_done < num_games:
            # Handle events
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    return
                if event.type == pygame.KEYDOWN and event.key == pygame.K_q:
                    return

            state_old = self.base_agent.get_state(self.game)
            action = self.base_agent.get_action(state_old)

            env_reward, done, score = self.game.play_step(action)
            state_new = self.base_agent.get_state(self.game)

            # Augment reward with human feedback model
            aug_reward = self.rlhf_agent.get_augmented_reward(
                state_old, action, env_reward
            )

            # Train with augmented reward
            self.base_agent.train_short_memory(
                state_old, action, aug_reward, state_new, done
            )
            self.base_agent.remember(
                state_old, action, aug_reward, state_new, done
            )

            # Render game so you can watch
            self.game.draw()
            self.game.clock.tick(60)

            if done:
                games_done += 1
                self.game.reset_game()
                self.base_agent.n_games += 1
                self.base_agent.train_long_memory()
                self.rlhf_agent.feedback_collector.end_trajectory()

                scores.append(score)
                avg_score = sum(scores) / len(scores)
                self.high_score = max(self.high_score, score)

                if score == self.high_score:
                    self.base_agent.model.save('rlhf_best.pth')

                if games_done % 10 == 0:
                    print(f"Game {games_done}/{num_games} | "
                          f"Score: {score} | "
                          f"Avg: {avg_score:.1f} | "
                          f"High: {self.high_score}")

        avg_final = sum(scores) / len(scores)
        print("\n✓ Fine-tuning complete!")
        print(f"  Avg: {avg_final:.1f} | High: {self.high_score}")

    def _quit_handler(self):
        """Save and quit."""
        print("\n>>> Saving...")
        stats = self.rlhf_agent.get_stats()

        if stats['total_feedback'] > 0:
            self.rlhf_agent.feedback_collector.save_feedback()
            if stats['total_feedback'] >= 10:
                self._train_reward_model()

        pygame.quit()
        return False

    def run_interactive_training(
        self, feedback_games=10, training_games=50
    ):
        """Run full RLHF pipeline."""
        print("\n" + "="*60)
        print("RLHF TRAINING PIPELINE")
        print("="*60)

        # Phase 1: Collect feedback
        if not self.collect_feedback_phase(feedback_games):
            return

        # Train reward model
        self._train_reward_model()

        # Phase 2: Fine-tune
        print("\nReady to fine-tune with your feedback!")
        self.fine_tune_with_rlhf(training_games)

        # Save final model
        self.base_agent.model.save('rlhf_final.pth')
        print("\n✓ RLHF complete! Saved as 'rlhf_final.pth'")

        # Final stats
        stats = self.rlhf_agent.get_stats()
        print("\nFinal Stats:")
        print(f"  Feedback: {stats['total_feedback']} "
              f"(+{stats['good']} -{stats['bad']} ~{stats['neutral']})")
        print(f"  High Score: {self.high_score}")
        print(f"  Games: {self.games_played}")

        pygame.quit()


def main():
    """Main entry point."""
    trainer = RLHFTrainer()

    # Customize these
    FEEDBACK_GAMES = 10
    TRAINING_GAMES = 50

    trainer.run_interactive_training(
        feedback_games=FEEDBACK_GAMES,
        training_games=TRAINING_GAMES
    )


if __name__ == '__main__':
    main()
