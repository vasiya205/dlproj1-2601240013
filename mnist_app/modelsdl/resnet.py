from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
import torch
from torch import nn


# My two classes. These must match the folder names inside dataset/train and dataset/test.
# Label 0 = non_defective (railway track is OK), label 1 = defective (track has a fault).
CLASSES = ["non_defective", "defective"]


class ResNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.start = nn.Conv2d(1, 8, 3, padding=1)
        self.conv1 = nn.Conv2d(8, 8, 3, padding=1)
        self.conv2 = nn.Conv2d(8, 8, 3, padding=1)
        self.classifier = nn.Linear(8 * 14 * 14, 1)

    def forward(self, x):
        x = torch.relu(self.start(x))          # Extract basic image features.
        skip = x                              # Keep a copy for the shortcut.
        x = torch.relu(self.conv1(x))
        x = torch.relu(self.conv2(x) + skip)  # Add original features (skip connection).
        x = torch.nn.functional.max_pool2d(x, 2)
        return self.classifier(x.flatten(1))  # Output one score: non_defective vs defective.

    @staticmethod
    def load(folder, split):
        images, labels = [], []
        for label, name in enumerate(CLASSES):
            for file in sorted((Path(folder) / split / name).glob('*.png')):
                image = Image.open(file).convert('L').resize((28, 28))
                images.append(np.asarray(image, dtype=np.float32) / 255)
                labels.append(label)
        if not images:
            raise FileNotFoundError(f'No images found in {folder}/{split}')
        return (torch.tensor(np.array(images))[:, None],
                torch.tensor(labels, dtype=torch.float32).view(-1, 1))

    def run(self, folder='dataset'):
        # Store the graphs for display on the Django Results page.
        output_dir = Path('media') / 'resnet'
        output_dir.mkdir(parents=True, exist_ok=True)

        torch.manual_seed(7)
        train_x, train_y = self.load(folder, 'train')
        test_x, test_y = self.load(folder, 'test')
        optimizer = torch.optim.Adam(self.parameters(), lr=0.01)
        loss_fn = nn.BCEWithLogitsLoss()
        losses = []

        self.train()
        for epoch in range(5):
            optimizer.zero_grad()
            loss = loss_fn(self(train_x), train_y)
            loss.backward()                   # Calculate gradients.
            optimizer.step()                   # Update weights.
            losses.append(loss.item())
            print(f'Epoch {epoch + 1}: loss = {loss.item():.4f}')

        self.eval()
        with torch.no_grad():
            predicted = (torch.sigmoid(self(test_x)) >= 0.5).int().flatten().numpy()
        actual = test_y.int().flatten().numpy()
        print(f'Test accuracy: {(predicted == actual).mean() * 100:.1f}% '
              f'({(predicted == actual).sum()}/{len(actual)})')

        # Save the five-epoch training-loss graph.
        fig, ax = plt.subplots(figsize=(5, 3))
        ax.plot(range(1, 6), losses, marker='o')
        ax.set_xticks(range(1, 6))
        ax.set_xlabel('Epoch')
        ax.set_ylabel('Training loss')
        ax.set_title('Tiny ResNet Training Loss')
        fig.tight_layout()
        fig.savefig(output_dir / 'loss.png', dpi=150)
        plt.close(fig)
        print('Saved: media/resnet/loss.png')

        fig, axes = plt.subplots(1, len(test_x), figsize=(9, 2.8))
        for i, ax in enumerate(np.ravel(axes)):
            ax.imshow(test_x[i, 0].numpy(), cmap='gray')
            ax.set_title(f'Actual: {CLASSES[int(actual[i])]}\nPredicted: {CLASSES[int(predicted[i])]}')
            ax.axis('off')
        fig.suptitle('Tiny ResNet — Test Predictions')
        fig.tight_layout()
        fig.savefig(output_dir / 'predictions.png', dpi=150)
        plt.close(fig)
        print('Saved: media/resnet/predictions.png')
        return self


if __name__ == '__main__':
    ResNet().run()
