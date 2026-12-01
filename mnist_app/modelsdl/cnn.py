from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
import torch
from torch import nn

# My two classes. These must match the folder names inside dataset/train and dataset/test.
# Label 0 = non_defective (railway track is OK), label 1 = defective (track has a fault).
CLASSES = ["non_defective", "defective"]


class CNN:
    def __init__(self, folder="dataset"):
        self.folder = Path(folder)

    def load(self, split):
        images, labels = [], []
        for label, name in enumerate(CLASSES):
            for file in sorted((self.folder / split / name).glob("*.png")):
                pixels = np.array(Image.open(file).convert("L").resize((28, 28)), dtype="float32") / 255
                images.append(pixels[None])  # Shape: 1 channel × 28 × 28.
                labels.append(label)
        if not images:
            raise FileNotFoundError(f"Place PNG images inside {self.folder / split}/{CLASSES[0]} and /{CLASSES[1]}")
        return torch.tensor(np.array(images)), torch.tensor(labels, dtype=torch.float32)[:, None]

    def make_model(self, activation="ReLU", dropout=0.0, init="He"):
        act = {"ReLU": nn.ReLU, "GeLU": nn.GELU, "SiLU": nn.SiLU}[activation]
        model = nn.Sequential(
            nn.Conv2d(1, 4, kernel_size=3, padding=1), act(),  # Learn 4 feature maps.
            nn.MaxPool2d(2),                                   # 28×28 -> 14×14.
            nn.Flatten(),
            nn.Linear(4 * 14 * 14, 8), act(),
            nn.Dropout(dropout),
            nn.Linear(8, 1)                                    # One binary output score.
        )
        for layer in model.modules():
            if isinstance(layer, (nn.Conv2d, nn.Linear)):
                if init == "He":
                    nn.init.kaiming_normal_(layer.weight, nonlinearity="relu")
                else:
                    nn.init.xavier_normal_(layer.weight)
                nn.init.zeros_(layer.bias)
        return model

    def train(self, x, y, activation="ReLU", optimizer_name="Adam", init="He", dropout=0.0,
              weight_decay=0.0, clip=None, augmentation=False):
        torch.manual_seed(7)  # Repeatable model initialization.
        model = self.make_model(activation, dropout, init)
        loss_fn = nn.BCEWithLogitsLoss()  # Stable binary cross-entropy.
        optimizer_class = torch.optim.SGD if optimizer_name == "SGD" else torch.optim.Adam
        optimizer = optimizer_class(model.parameters(), lr=0.01, weight_decay=weight_decay)
        history = []
        for epoch in range(5):
            model.train()
            inputs = x
            # Shift by one pixel on alternate epochs for simple augmentation.
            if augmentation and epoch % 2:
                inputs = torch.roll(x, shifts=1, dims=3)
            optimizer.zero_grad()
            loss = loss_fn(model(inputs), y)  # Forward pass.
            loss.backward()                    # Backpropagation.
            if clip is not None:
                nn.utils.clip_grad_norm_(model.parameters(), clip)
            optimizer.step()                   # Update weights.
            history.append(loss.item())
        return model, history

    def run(self):
        output_dir = Path("media") / "cnn"
        output_dir.mkdir(parents=True, exist_ok=True)

        x_train, y_train = self.load("train")
        x_test, y_test = self.load("test")
        print(f"Training: {len(x_train)} images | Testing: {len(x_test)} images")
        print(f"Binary labels: {CLASSES[0]} → 0, {CLASSES[1]} → 1")

        # Train the reference CNN for 5 epochs (with gradient clipping).
        model, losses = self.train(x_train, y_train, clip=1.0)
        model.eval()
        with torch.no_grad():
            scores = torch.sigmoid(model(x_test)).flatten().numpy()
        predicted = (scores >= 0.5).astype(int)
        actual = y_test.flatten().numpy().astype(int)
        print("Test accuracy:", f"{(predicted == actual).mean()*100:.1f}%")
        for a, p, s in zip(actual, predicted, scores):
            confidence = s if p else 1 - s
            print(f"Actual: {CLASSES[int(a)]} | Predicted: {CLASSES[int(p)]} | Confidence: {confidence:.1%}")

        # Save test predictions.
        fig, ax = plt.subplots(1, 4, figsize=(10, 2.6))
        for i, axis in enumerate(ax):
            axis.imshow(x_test[i, 0], cmap="gray")
            axis.set_title(f"Actual {CLASSES[int(actual[i])]}\nPred {CLASSES[int(predicted[i])]}")
            axis.axis("off")
        fig.suptitle("CNN Test Predictions")
        fig.tight_layout()
        fig.savefig(output_dir / "predictions.png", dpi=150)
        plt.close(fig)
        print("Saved: media/cnn/predictions.png")

        # Save the input image and four learned convolution feature maps.
        with torch.no_grad():
            maps = model[0](x_test[:1])[0]
        fig, ax = plt.subplots(1, 5, figsize=(11, 2.4))
        ax[0].imshow(x_test[0, 0], cmap="gray")
        ax[0].set_title("Input")
        for i in range(4):
            ax[i + 1].imshow(maps[i], cmap="viridis")
            ax[i + 1].set_title(f"Filter {i + 1}")
        for axis in ax:
            axis.axis("off")
        fig.tight_layout()
        fig.savefig(output_dir / "feature_maps.png", dpi=150)
        plt.close(fig)
        print("Saved: media/cnn/feature_maps.png")

        # Change one setting at a time; each tiny model trains for 5 epochs.
        cases = [
            ("Baseline (ReLU, He, Adam)", {}),
            ("GeLU activation", {"activation": "GeLU"}),
            ("SiLU activation", {"activation": "SiLU"}),
            ("Xavier initialization", {"init": "Xavier"}),
            ("SGD optimizer", {"optimizer_name": "SGD"}),
            ("Dropout", {"dropout": 0.2}),
            ("L2 weight decay", {"weight_decay": 0.01}),
            ("Gradient clipping", {"clip": 1.0}),
            ("Image shift augmentation", {"augmentation": True}),
        ]
        plt.figure(figsize=(8, 5))
        for label, options in cases:
            _, values = self.train(x_train, y_train, **options)
            plt.plot(range(1, 6), values, marker=".", label=label)
        plt.title("CNN Training Techniques (Tiny Dataset)")
        plt.xlabel("Epoch")
        plt.ylabel("Training Loss")
        plt.xticks(range(1, 6))
        plt.legend(fontsize=8)
        plt.tight_layout()
        plt.savefig(output_dir / "techniques.png", dpi=150)
        plt.close()
        print("Saved: media/cnn/techniques.png")

        print("Note: 4 test images are too few for reliable accuracy comparisons.")
        return model

if __name__ == "__main__":
    CNN().run()
