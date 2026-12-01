from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
import torch
from torch import nn

# My two classes. These must match the folder names inside dataset/train and dataset/test.
# Label 0 = non_defective (railway track is OK), label 1 = defective (track has a fault).
CLASSES = ["non_defective", "defective"]


class Perceptron:
    def __init__(self, folder="dataset"):
        self.folder = Path(folder)

    def load(self, split):
        images, labels = [], []
        for label, name in enumerate(CLASSES):
            for file in sorted((self.folder / split / name).glob("*.png")):
                image = Image.open(file).convert("L").resize((28, 28))
                images.append(np.asarray(image, dtype=np.float32).reshape(-1) / 255)
                labels.append(label)  # 0 = non_defective, 1 = defective.
        if not images:
            raise FileNotFoundError(f"No PNG images in {self.folder / split}")
        return torch.tensor(np.array(images)), torch.tensor(labels, dtype=torch.float32).view(-1, 1)

    def run(self):
        # Create a folder to store perceptron graphs
        output_dir = Path("media") / "perceptron"
        output_dir.mkdir(parents=True, exist_ok=True)

        torch.manual_seed(7)  # Repeatable classroom demonstration.
        x_train, y_train = self.load("train")
        x_test, y_test = self.load("test")

        # One linear neuron: 784 input pixels -> one binary score.
        model = nn.Linear(784, 1)
        loss_fn = nn.BCEWithLogitsLoss()  # Includes sigmoid internally.
        optimizer = torch.optim.SGD(model.parameters(), lr=0.5)
        losses = []

        for epoch in range(5):  # Maximum five training epochs.
            model.train()
            optimizer.zero_grad()
            loss = loss_fn(model(x_train), y_train)
            loss.backward()  # Calculate gradients.
            optimizer.step()  # Update weights and bias.
            losses.append(loss.item())
            print(f"Epoch {epoch + 1}: loss = {loss.item():.4f}")

        model.eval()
        with torch.no_grad():
            probabilities = torch.sigmoid(model(x_test)).flatten()
            predicted = (probabilities >= 0.5).int().numpy()
        actual = y_test.flatten().int().numpy()
        accuracy = (predicted == actual).mean() * 100
        print(f"Test accuracy: {accuracy:.1f}% ({sum(predicted == actual)}/{len(actual)})")

        # Plot loss and save it.
        fig, ax = plt.subplots(figsize=(5, 3))
        ax.plot(range(1, 6), losses, marker="o")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Loss")
        ax.set_title("Training Loss")
        ax.set_xticks(range(1, 6))
        fig.tight_layout()
        fig.savefig(output_dir / "loss.png", dpi=150)
        plt.close(fig)
        print("Saved: media/perceptron/loss.png")

        # Plot the four real test-image predictions and save them.
        fig, axes = plt.subplots(1, len(x_test), figsize=(9, 2.8))
        for i, ax in enumerate(np.ravel(axes)):
            ax.imshow(x_test[i].reshape(28, 28), cmap="gray")
            pred_name = CLASSES[int(predicted[i])]
            truth = CLASSES[int(actual[i])]
            ax.set_title(f"Actual: {truth}\nPredicted: {pred_name}", fontsize=10)
            ax.axis("off")
        plt.suptitle("Predictions on Unseen Test Images")
        plt.tight_layout()
        fig.savefig(output_dir / "predictions.png", dpi=150)
        plt.close(fig)
        print("Saved: media/perceptron/predictions.png")
        return model

if __name__ == "__main__":
    Perceptron().run()
