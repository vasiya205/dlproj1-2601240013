from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
import torch
from torch import nn


# My two classes. These must match the folder names inside dataset/train and dataset/test.
# Label 0 = non_defective (railway track is OK), label 1 = defective (track has a fault).
CLASSES = ["non_defective", "defective"]


class LSTM(nn.Module):
    """Small LSTM: each image is a sequence of 28 rows."""

    def __init__(self, variant='simple'):
        super().__init__()
        self.variant = variant
        self.memory = nn.LSTM(
            input_size=28, hidden_size=16, batch_first=True,
            bidirectional=(variant == 'bidirectional'),
            num_layers=2 if variant == 'stacked' else 1
        )
        self.output = nn.Linear(32 if variant == 'bidirectional' else 16, 1)

    def forward(self, images):
        rows = images.squeeze(1)             # 28 rows, each with 28 pixel values
        _, (hidden, _) = self.memory(rows)   # LSTM maintains hidden and cell states
        if self.variant == 'bidirectional':
            features = torch.cat((hidden[-2], hidden[-1]), dim=1)
        else:
            features = hidden[-1]           # Last layer's final hidden state
        return self.output(features)         # Score for class "defective"

    @staticmethod
    def load(folder, split):
        images, labels = [], []
        for label, name in enumerate(CLASSES):
            for file in sorted((Path(folder) / split / name).glob('*.png')):
                pixels = np.array(Image.open(file).convert('L').resize((28, 28)), dtype=np.float32) / 255
                images.append(pixels)
                labels.append(label)
        if not images:
            raise FileNotFoundError(f'No PNG images in {folder}/{split}')
        return (torch.tensor(np.array(images))[:, None],
                torch.tensor(labels, dtype=torch.float32)[:, None])

    def run(self, folder='dataset'):
        # Save plots separately for each LSTM variant.
        output_dir = Path('media') / 'lstm'
        output_dir.mkdir(parents=True, exist_ok=True)

        train_x, train_y = self.load(folder, 'train')
        test_x, test_y = self.load(folder, 'test')
        optimizer = torch.optim.Adam(self.parameters(), lr=0.01)
        criterion = nn.BCEWithLogitsLoss()
        losses = []
        for epoch in range(5):
            self.train()
            optimizer.zero_grad()
            loss = criterion(self(train_x), train_y)
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
            print(f'{self.variant:14} Epoch {epoch + 1}: loss {loss.item():.4f}')

        self.eval()
        with torch.no_grad():
            prediction = (torch.sigmoid(self(test_x)) >= 0.5).int().flatten().numpy()
        actual = test_y.int().flatten().numpy()
        correct = (prediction == actual).sum()
        print(f'{self.variant}: {correct}/4 correct ({correct / 4:.0%})')
        # Show training loss and prediction counts for this variation.
        fig, axes = plt.subplots(1, 2, figsize=(9, 3))
        axes[0].plot(range(1, 6), losses, marker='o')
        axes[0].set(xlabel='Epoch', ylabel='Loss', title=f'{self.variant.title()} LSTM Loss')
        axes[1].bar(['Correct', 'Incorrect'], [correct, len(actual) - correct])
        axes[1].set(title='Test Predictions', ylim=(0, len(actual)))
        fig.tight_layout()
        loss_path = output_dir / f'{self.variant}_loss.png'
        fig.savefig(loss_path, dpi=150)
        plt.close(fig)
        print(f'Saved: {loss_path.as_posix()}')

        # Display predictions for all four test images.
        fig, axes = plt.subplots(1, 4, figsize=(9, 2.5))
        for i, ax in enumerate(axes):
            ax.imshow(test_x[i, 0], cmap='gray')
            ax.set_title(f'Actual: {CLASSES[int(actual[i])]}\nPred: {CLASSES[int(prediction[i])]}')
            ax.axis('off')
        fig.suptitle(f'{self.variant.title()} LSTM Predictions')
        fig.tight_layout()
        prediction_path = output_dir / f'{self.variant}_predictions.png'
        fig.savefig(prediction_path, dpi=150)
        plt.close(fig)
        print(f'Saved: {prediction_path.as_posix()}')
        return losses, test_x, actual, prediction


# Fix random initialization for repeatable classroom runs.
torch.manual_seed(7)

if __name__ == "__main__":
    LSTM('simple').run()
    LSTM('bidirectional').run()
    LSTM('stacked').run()
