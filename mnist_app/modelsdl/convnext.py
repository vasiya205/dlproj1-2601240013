from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")  # Save plots without opening windows in Django.
import matplotlib.pyplot as plt
from PIL import Image
import torch
from torch import nn


# My two classes. These must match the folder names inside dataset/train and dataset/test.
# Label 0 = non_defective (railway track is OK), label 1 = defective (track has a fault).
CLASSES = ["non_defective", "defective"]


class ConvNeXt(nn.Module):
    """Tiny ConvNeXt-style classifier for railway track images (non_defective vs defective)."""

    def __init__(self):
        super().__init__()
        self.stem = nn.Conv2d(1, 8, 3, padding=1)       # Convert the image into 8 feature maps.
        self.depthwise = nn.Conv2d(8, 8, 7, padding=3, groups=8)  # One filter per channel.
        self.norm = nn.GroupNorm(1, 8)                   # Normalize the feature maps.
        self.expand = nn.Conv2d(8, 16, 1)               # Mix and expand channels.
        self.project = nn.Conv2d(16, 8, 1)              # Return to 8 channels.
        self.output = nn.Linear(8 * 4 * 4, 1)           # One score for binary classification.

    def forward(self, x):
        x = self.stem(x)
        skip = x                                        # Save original features.
        x = self.depthwise(x)
        x = self.norm(x)
        x = self.project(torch.nn.functional.gelu(self.expand(x)))
        x = x + skip                                   # Residual (skip) connection.
        x = torch.nn.functional.adaptive_avg_pool2d(x, 4)
        return self.output(x.flatten(1))               # Raw prediction score.

    @staticmethod
    def load(folder, split):
        images, labels = [], []
        for label, name in enumerate(CLASSES):
            for path in sorted((Path(folder) / split / name).glob('*.png')):
                image = Image.open(path).convert('L').resize((28, 28))
                images.append(np.asarray(image, dtype=np.float32) / 255)
                labels.append(label)  # 0 = non_defective, 1 = defective.
        if not images:
            raise FileNotFoundError(f'No images found in {folder}/{split}')
        return torch.tensor(np.array(images))[:, None], torch.tensor(labels, dtype=torch.float32).view(-1, 1)

    def run(self, folder='dataset'):
        # Store the graphs where the Django Results page can display them.
        output_dir = Path('media') / 'convnext'
        output_dir.mkdir(parents=True, exist_ok=True)

        torch.manual_seed(7)
        train_x, train_y = self.load(folder, 'train')
        test_x, test_y = self.load(folder, 'test')
        optimizer = torch.optim.Adam(self.parameters(), lr=0.01)
        criterion = nn.BCEWithLogitsLoss()
        losses = []

        self.train()
        for epoch in range(5):
            optimizer.zero_grad()
            loss = criterion(self(train_x), train_y)     # Forward pass and loss.
            loss.backward()                              # Compute gradients.
            optimizer.step()                              # Update model weights.
            losses.append(loss.item())
            print(f'Epoch {epoch + 1}: loss = {loss.item():.4f}')

        self.eval()
        with torch.no_grad():
            predicted = (torch.sigmoid(self(test_x)) >= 0.5).int().flatten().numpy()
        actual = test_y.int().flatten().numpy()
        correct = int((predicted == actual).sum())
        print(f'Test accuracy: {100 * correct / len(actual):.1f}% ({correct}/{len(actual)})')
        print(f'Model parameters: {sum(p.numel() for p in self.parameters()):,}')

        plt.figure(figsize=(5, 3))
        plt.plot(range(1, 6), losses, marker='o')
        plt.xticks(range(1, 6))
        plt.xlabel('Epoch')
        plt.ylabel('Training loss')
        plt.title('Tiny ConvNeXt-style — Training Loss')
        plt.tight_layout()
        plt.savefig(output_dir / 'loss.png', dpi=150)
        plt.close()
        print('Saved: media/convnext/loss.png')

        fig, axes = plt.subplots(1, len(test_x), figsize=(9, 2.8))
        for i, ax in enumerate(np.ravel(axes)):
            ax.imshow(test_x[i, 0].numpy(), cmap='gray')
            ax.set_title(f'Actual: {CLASSES[int(actual[i])]}\nPredicted: {CLASSES[int(predicted[i])]}')
            ax.axis('off')
        fig.suptitle('Tiny ConvNeXt-style — Test Predictions')
        plt.tight_layout()
        fig.savefig(output_dir / 'predictions.png', dpi=150)
        plt.close(fig)
        print('Saved: media/convnext/predictions.png')
        return self


if __name__ == '__main__':
    ConvNeXt().run()
