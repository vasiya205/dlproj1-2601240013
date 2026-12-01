from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
import torch
from torch import nn


# My two classes. These must match the folder names inside dataset/train and dataset/test.
# Label 0 = non_defective (railway track is OK), label 1 = defective (track has a fault).
CLASSES = ["non_defective", "defective"]


class ViT(nn.Module):
    """Tiny Vision Transformer: patches -> self-attention -> class prediction."""

    def __init__(self):
        super().__init__()
        self.patches = nn.Conv2d(1, 16, kernel_size=7, stride=7)  # 28x28 -> 16 patches.
        self.position = nn.Parameter(torch.zeros(1, 16, 16))     # Store patch positions.
        self.attention = nn.MultiheadAttention(16, 2, batch_first=True)
        self.norm = nn.LayerNorm(16)
        self.output = nn.Linear(16, 1)                       # Binary classification score.

    def forward(self, images):
        x = self.patches(images).flatten(2).transpose(1, 2)  # (batch, 16, 16).
        x = x + self.position                               # Add position information.
        attended, self.weights = self.attention(x, x, x)    # Each patch attends to others.
        x = self.norm(x + attended)                         # Residual connection.
        return self.output(x.mean(dim=1))                   # Combine patches -> score.

    @staticmethod
    def load(folder, split):
        images, labels = [], []
        for label, name in enumerate(CLASSES):
            for file in sorted((Path(folder) / split / name).glob('*.png')):
                images.append(np.asarray(Image.open(file).convert('L').resize((28, 28)), dtype=np.float32) / 255)
                labels.append(label)       # Class 2=0, class 8=1.
        if not images:
            raise FileNotFoundError(f'No images in {folder}/{split}')
        return torch.tensor(np.array(images))[:, None], torch.tensor(labels, dtype=torch.float32)[:, None]

    def run(self, folder='dataset'):
        # Save plots for the Django results page.
        output_dir = Path('media') / 'vit'
        output_dir.mkdir(parents=True, exist_ok=True)

        torch.manual_seed(7)
        train_x, train_y = self.load(folder, 'train')
        test_x, test_y = self.load(folder, 'test')
        optimizer = torch.optim.Adam(self.parameters(), lr=0.01)
        loss_fn = nn.BCEWithLogitsLoss()
        losses = []
        for epoch in range(5):
            self.train()
            optimizer.zero_grad()
            loss = loss_fn(self(train_x), train_y)           # Predict and calculate loss.
            loss.backward()                                  # Backpropagation.
            optimizer.step()                                  # Update weights.
            losses.append(loss.item())
            print(f'Epoch {epoch + 1}: loss = {loss.item():.4f}')

        self.eval()
        with torch.no_grad():
            predicted = (torch.sigmoid(self(test_x)) >= 0.5).int().flatten().numpy()
            attention = self.weights[0].numpy()             # Attention between 16 patches.
        actual = test_y.int().flatten().numpy()
        correct = int((predicted == actual).sum())
        print(f'Test accuracy: {100 * correct / len(actual):.1f}% ({correct}/{len(actual)})')
        print(f'Model parameters: {sum(p.numel() for p in self.parameters()):,}')

        fig, axes = plt.subplots(1, 3, figsize=(12, 3))
        axes[0].imshow(test_x[0, 0], cmap='gray')
        axes[0].set_title('Track image (7x7 patches)')
        axes[0].set_xticks(np.arange(-.5, 28, 7), minor=True)
        axes[0].set_yticks(np.arange(-.5, 28, 7), minor=True)
        axes[0].grid(which='minor', linewidth=1)
        axes[0].tick_params(which='both', bottom=False, left=False, labelbottom=False, labelleft=False)
        axes[1].imshow(attention, cmap='viridis')
        axes[1].set_title('Patch attention (16 x 16)')
        axes[1].set_xlabel('Key patch')
        axes[1].set_ylabel('Query patch')
        axes[2].plot(range(1, 6), losses, marker='o')
        axes[2].set_title('Training loss')
        axes[2].set_xlabel('Epoch')
        fig.tight_layout()
        fig.savefig(output_dir / 'attention.png', dpi=150)
        plt.close(fig)
        print('Saved: media/vit/attention.png')

        fig, axes = plt.subplots(1, len(test_x), figsize=(9, 2.8))
        for i, ax in enumerate(np.ravel(axes)):
            ax.imshow(test_x[i, 0], cmap='gray')
            ax.set_title(f'Actual: {CLASSES[int(actual[i])]}\nPredicted: {CLASSES[int(predicted[i])]}')
            ax.axis('off')
        fig.suptitle('ViT — Test predictions')
        fig.tight_layout()
        fig.savefig(output_dir / 'predictions.png', dpi=150)
        plt.close(fig)
        print('Saved: media/vit/predictions.png')
        return self


if __name__ == '__main__':
    ViT().run()
