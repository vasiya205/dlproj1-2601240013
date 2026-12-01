from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")  # Save figures without opening windows (Django-friendly).
import matplotlib.pyplot as plt
from PIL import Image
import torch
from torch import nn

# My two classes. These must match the folder names inside dataset/train and dataset/test.
# Label 0 = non_defective (railway track is OK), label 1 = defective (track has a fault).
CLASSES = ["non_defective", "defective"]


class MLP:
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
            raise FileNotFoundError(f"No PNG images found in {self.folder / split}")
        return torch.tensor(np.array(images)), torch.tensor(labels, dtype=torch.float32).view(-1, 1)

    def run(self):
        # Store generated plots where the Django app can display them.
        output_dir = Path("media") / "mlp"
        output_dir.mkdir(parents=True, exist_ok=True)

        torch.manual_seed(7)  # Repeatable training results.
        x_train, y_train = self.load("train")
        x_test, y_test = self.load("test")

        # 784 pixels -> 16 hidden neurons (ReLU) -> 1 output score.
        model = nn.Sequential(nn.Linear(784, 16), nn.ReLU(), nn.Linear(16, 1))
        loss_fn = nn.BCEWithLogitsLoss()  # Binary loss; sigmoid included.
        optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
        losses = []

        for epoch in range(5):
            optimizer.zero_grad()
            loss = loss_fn(model(x_train), y_train)  # Forward pass and loss.
            loss.backward()  # Backpropagation: calculate gradients.
            optimizer.step()  # Update weights.
            losses.append(loss.item())
            print(f"Epoch {epoch + 1}: loss = {loss.item():.4f}")

        model.eval()
        with torch.no_grad():
            predicted = (torch.sigmoid(model(x_test)) >= 0.5).int().flatten().numpy()
        actual = y_test.int().flatten().numpy()
        accuracy = (predicted == actual).mean() * 100
        print(f"Test accuracy: {accuracy:.1f}% ({(predicted == actual).sum()}/{len(actual)})")

        # Show how the training loss changes across five epochs.
        fig, ax = plt.subplots(figsize=(5, 3))
        ax.plot(range(1, 6), losses, marker="o")
        ax.set_xticks(range(1, 6))
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Training loss")
        ax.set_title("MLP Training Loss")
        fig.tight_layout()
        fig.savefig(output_dir / "loss.png", dpi=150)
        plt.close(fig)
        print("Saved: media/mlp/loss.png")

        # Show the four test images and their predicted classes.
        fig, axes = plt.subplots(1, len(x_test), figsize=(9, 2.8))
        for i, ax in enumerate(np.ravel(axes)):
            ax.imshow(x_test[i].reshape(28, 28), cmap="gray")
            ax.set_title(f"Actual: {CLASSES[int(actual[i])]}\nPredicted: {CLASSES[int(predicted[i])]}", fontsize=10)
            ax.axis("off")
        fig.suptitle("MLP Predictions on Test Images")
        fig.tight_layout()
        fig.savefig(output_dir / "predictions.png", dpi=150)
        plt.close(fig)
        print("Saved: media/mlp/predictions.png")
        return model

if __name__ == "__main__":
    MLP().run()
