from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
import torch
from torch import nn


# My two classes. These must match the folder names inside dataset/train and dataset/test.
# Label 0 = non_defective (railway track is OK), label 1 = defective (track has a fault).
CLASSES = ["non_defective", "defective"]


class RNN(nn.Module):
    """Tiny RNN for railway track images: read 28 image rows as a sequence."""

    def __init__(self, variant='simple'):
        super().__init__()
        self.variant = variant
        self.recurrent = nn.RNN(
            input_size=28, hidden_size=16, batch_first=True,
            bidirectional=(variant == 'bidirectional'),
            num_layers=2 if variant == 'stacked' else 1,
            nonlinearity='tanh'
        )
        self.output = nn.Linear(32 if variant == 'bidirectional' else 16, 1)

    def forward(self, images):
        rows = images.squeeze(1)                 # (batch, 28 rows, 28 pixels)
        sequence, _ = self.recurrent(rows)       # Process rows in order
        features = sequence[:, -1, :]           # Last row's hidden representation
        return self.output(features)            # Score for class "defective"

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
        # Save each RNN variant's graphs with separate names.
        output_dir = Path('media') / 'rnn'
        output_dir.mkdir(parents=True, exist_ok=True)

        train_x, train_y = self.load(folder, 'train')
        test_x, test_y = self.load(folder, 'test')
        losses = []
        optimizer = torch.optim.Adam(self.parameters(), lr=0.01)
        criterion = nn.BCEWithLogitsLoss()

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
            predicted = (torch.sigmoid(self(test_x)) >= 0.5).int().flatten().numpy()
        actual = test_y.int().flatten().numpy()
        correct = int((predicted == actual).sum())
        print(f'{self.variant}: {correct}/{len(actual)} correct ({100*correct/len(actual):.0f}%)')
        # Show the results for this RNN variation.
        fig, axes = plt.subplots(1, 2, figsize=(8, 3))
        axes[0].imshow(test_x[0, 0], cmap='gray')
        axes[0].set_title('Input: 28 image rows')
        axes[0].axis('off')
        axes[1].plot(range(1, len(losses) + 1), losses, marker='o')
        axes[1].set(title=f'{self.variant.title()} RNN: training loss', xlabel='Epoch', ylabel='Loss')
        plt.tight_layout()
        loss_file = output_dir / f'{self.variant}_loss.png'
        fig.savefig(loss_file, dpi=150)
        plt.close(fig)
        print(f'Saved: {loss_file.as_posix()}')
    
        fig, axes = plt.subplots(1, len(test_x), figsize=(9, 2.4))
        for i, ax in enumerate(axes):
            ax.imshow(test_x[i, 0], cmap='gray')
            ax.set_title(f'Actual: {CLASSES[int(actual[i])]}\nPred: {CLASSES[int(predicted[i])]}')
            ax.axis('off')
        fig.suptitle(f'{self.variant.title()} RNN: test predictions')
        plt.tight_layout()
        predictions_file = output_dir / f'{self.variant}_predictions.png'
        fig.savefig(predictions_file, dpi=150)
        plt.close(fig)
        print(f'Saved: {predictions_file.as_posix()}')
        return losses, test_x, actual, predicted

if __name__ == '__main__':
    RNN('simple').run()
    RNN('bidirectional').run()
    RNN('stacked').run()
