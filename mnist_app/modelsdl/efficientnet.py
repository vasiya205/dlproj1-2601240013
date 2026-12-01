from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")  # Save plots without opening desktop windows.
import matplotlib.pyplot as plt
from PIL import Image
import torch
from torch import nn


# My two classes. These must match the folder names inside dataset/train and dataset/test.
# Label 0 = non_defective (railway track is OK), label 1 = defective (track has a fault).
CLASSES = ["non_defective", "defective"]


class EfficientNet(nn.Module):
    """Tiny EfficientNet-style classifier: MBConv + channel attention."""

    def __init__(self):
        super().__init__()
        self.stem = nn.Conv2d(1, 8, 3, padding=1)          # Make 8 feature maps.
        self.expand = nn.Conv2d(8, 16, 1)                 # Expand channels (MBConv).
        self.depthwise = nn.Conv2d(16, 16, 3, padding=1, groups=16)  # One filter per channel.
        self.attention = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(16, 4, 1),
                                       nn.ReLU(), nn.Conv2d(4, 16, 1), nn.Sigmoid())
        self.project = nn.Conv2d(16, 8, 1)                 # Reduce channels again.
        self.output = nn.Linear(8 * 4 * 4, 1)             # Binary classification score.

    def forward(self, x):
        x = torch.nn.functional.silu(self.stem(x))         # SiLU activation.
        skip = x                                          # Save for shortcut connection.
        x = torch.nn.functional.silu(self.expand(x))
        x = torch.nn.functional.silu(self.depthwise(x))
        x = self.project(x * self.attention(x)) + skip     # Channel attention + skip.
        x = torch.nn.functional.adaptive_avg_pool2d(x, 4) # Keep a small 4 x 4 feature map.
        return self.output(x.flatten(1))                  # Raw score (logit).

    @staticmethod
    def load(folder, split):
        images, labels = [], []
        for label, name in enumerate(CLASSES):
            for file in sorted((Path(folder) / split / name).glob('*.png')):
                image = Image.open(file).convert('L').resize((28, 28))
                images.append(np.asarray(image, dtype=np.float32) / 255)
                labels.append(label)     # non_defective -> 0; defective -> 1.
        if not images:
            raise FileNotFoundError(f'No images in {folder}/{split}')
        return (torch.tensor(np.array(images))[:, None],
                torch.tensor(labels, dtype=torch.float32).view(-1, 1))

    def run(self, folder='dataset'):
        # Save graphs in the Django project's media folder.
        output_dir = Path('media') / 'efficientnet'
        output_dir.mkdir(parents=True, exist_ok=True)

        torch.manual_seed(7)
        train_x, train_y = self.load(folder, 'train')
        test_x, test_y = self.load(folder, 'test')
        optimizer = torch.optim.Adam(self.parameters(), lr=0.01)
        loss_fn = nn.BCEWithLogitsLoss()                   # Binary classification loss.
        losses = []

        self.train()
        for epoch in range(5):
            optimizer.zero_grad()
            loss = loss_fn(self(train_x), train_y)        # Forward pass + loss.
            loss.backward()                               # Backpropagation.
            optimizer.step()                               # Update weights.
            losses.append(loss.item())
            print(f'Epoch {epoch + 1}: loss = {loss.item():.4f}')

        self.eval()
        with torch.no_grad():
            predictions = (torch.sigmoid(self(test_x)) >= 0.5).int().flatten().numpy()
        actual = test_y.int().flatten().numpy()
        print(f'Test accuracy: {(predictions == actual).mean() * 100:.1f}% '
              f'({(predictions == actual).sum()}/{len(actual)})')
        print(f'Model parameters: {sum(p.numel() for p in self.parameters()):,}')

        # Save the training-loss graph.
        fig, ax = plt.subplots(figsize=(5, 3))
        ax.plot(range(1, 6), losses, marker='o')
        ax.set_xticks(range(1, 6))
        ax.set_xlabel('Epoch')
        ax.set_ylabel('Training loss')
        ax.set_title('Tiny EfficientNet-style — Training Loss')
        fig.tight_layout()
        fig.savefig(output_dir / 'loss.png', dpi=150)
        plt.close(fig)
        print('Saved: media/efficientnet/loss.png')

        fig, axes = plt.subplots(1, len(test_x), figsize=(9, 2.8))
        for i, ax in enumerate(np.ravel(axes)):
            ax.imshow(test_x[i, 0].numpy(), cmap='gray')
            ax.set_title(f'Actual: {CLASSES[int(actual[i])]}\n'
                         f'Predicted: {CLASSES[int(predictions[i])]}')
            ax.axis('off')
        fig.suptitle('Tiny EfficientNet-style — Test Predictions')
        fig.tight_layout()
        fig.savefig(output_dir / 'predictions.png', dpi=150)
        plt.close(fig)
        print('Saved: media/efficientnet/predictions.png')
        return self


if __name__ == '__main__':
    EfficientNet().run()
