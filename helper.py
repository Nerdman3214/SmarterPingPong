import matplotlib.pyplot as plt

plt.ion()  # Interactive mode on for real-time plotting


def plot(scores, mean_scores):
    # FIX 31: Wrapped in try/except to prevent crash on headless servers
    try:
        plt.clf()  # Clear the figure for the next plot
        plt.plot(scores, label='Score')
        plt.plot(mean_scores, label='Mean Score')
        plt.xlabel('Games')
        plt.ylabel('Score')
        plt.title('Training Progress')
        plt.legend()
        plt.draw()
        plt.pause(0.001)
    except Exception:
        pass


def save_plot(scores, mean_scores):
    plt.figure(figsize=(12, 6))
    plt.plot(scores, label='Score')
    plt.plot(mean_scores, label='Mean Score')
    plt.xlabel('Games')
    plt.ylabel('Score')
    plt.title('Training Progress')
    plt.legend()
    plt.savefig('training_progress.png')  # Save the plot as an image file
    plt.close()  # Close the figure
