from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
import torch
from torch import nn


# My two classes. These must match the folder names inside dataset/train and dataset/test.
# Label 0 = non_defective (railway track is OK), label 1 = defective (track has a fault).
CLASSES = ["non_defective", "defective"]


class Transformer(nn.Module):
    """Four tiny attention-based models for railway track images (non_defective vs defective)."""

    def __init__(self, variant='basic'):
        super().__init__()
        self.variant = variant
        self.embed = nn.Linear(28, 16)               # Each image row becomes a token
        self.position = nn.Embedding(28, 16)          # Row order information
        self.attention = nn.MultiheadAttention(16, 2, batch_first=True)
        self.encoder = nn.TransformerEncoderLayer(16, 2, 32, dropout=0, batch_first=True)
        self.decoder = nn.TransformerDecoderLayer(16, 2, 32, dropout=0, batch_first=True)
        self.query = nn.Parameter(torch.randn(1, 1, 16) * 0.02)
        self.output = nn.Linear(16, 1)                # Binary classification score

    def forward(self, images):
        rows = images.squeeze(1)                     # [batch, 28 rows, 28 pixels]
        x = self.embed(rows) + self.position(torch.arange(28))
        if self.variant == 'basic':
            x, _ = self.attention(x, x, x)             # Query, key and value from same image
            features = x.mean(dim=1)                 # Average row features
        elif self.variant == 'encoder':
            features = self.encoder(x).mean(dim=1)    # Encoder learns contextual features
        elif self.variant == 'decoder':
            mask = torch.triu(torch.ones(28, 28, device=x.device), diagonal=1).bool()
            x, _ = self.attention(x, x, x, attn_mask=mask)  # No attention to future rows
            features = x[:, -1]                      # Last row sees all earlier rows
        elif self.variant == 'encoder_decoder':
            memory = self.encoder(x)                  # Encoder processes image rows
            query = self.query.expand(x.size(0), -1, -1)
            features = self.decoder(query, memory)[:, 0]  # Decoder attends to image
        else:
            raise ValueError('Unknown Transformer variant')
        return self.output(features)

    @staticmethod
    def load(folder, split):
        images, labels = [], []
        for label, name in enumerate(CLASSES):
            for file in sorted((Path(folder) / split / name).glob('*.png')):
                pixels = np.array(Image.open(file).convert('L').resize((28, 28)), dtype=np.float32) / 255
                images.append(pixels)
                labels.append(label)
        if not images:
            raise FileNotFoundError(f'No PNG images found in {folder}/{split}')
        return (torch.tensor(np.array(images))[:, None],
                torch.tensor(labels, dtype=torch.float32)[:, None])

    def run(self, folder='dataset'):
        # Store graphs for this Transformer variant in Django's media folder.
        output_dir = Path('media') / 'transformer'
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
            print(f'{self.variant:15} Epoch {epoch + 1}: loss {loss.item():.4f}')

        self.eval()
        with torch.no_grad():
            prediction = (torch.sigmoid(self(test_x)) >= 0.5).int().flatten().numpy()
        actual = test_y.int().flatten().numpy()
        correct = int((prediction == actual).sum())
        print(f'{self.variant}: {correct}/{len(actual)} correct ({correct / len(actual):.0%})')

        # Save this variant's training loss graph for the Django Results page.
        fig, ax = plt.subplots(figsize=(5, 3))
        ax.plot(range(1, 6), losses, marker='o')
        ax.set_title(f'{self.variant.replace("_", " ").title()} — Training loss')
        ax.set_xlabel('Epoch')
        ax.set_ylabel('Loss')
        ax.set_xticks(range(1, 6))
        fig.tight_layout()
        loss_path = output_dir / f'{self.variant}_loss.png'
        fig.savefig(loss_path, dpi=150)
        plt.close(fig)
        print(f'Saved: {loss_path.as_posix()}')

        # Save the actual and predicted classes for all four test images.
        fig, axes = plt.subplots(1, len(test_x), figsize=(9, 2.5))
        for i, ax in enumerate(np.ravel(axes)):
            ax.imshow(test_x[i, 0], cmap='gray')
            ax.set_title(f'Actual: {CLASSES[int(actual[i])]}\nPred: {CLASSES[int(prediction[i])]}')
            ax.axis('off')
        fig.suptitle(f'{self.variant.replace("_", " ").title()} — Test predictions')
        fig.tight_layout()
        prediction_path = output_dir / f'{self.variant}_predictions.png'
        fig.savefig(prediction_path, dpi=150)
        plt.close(fig)
        print(f'Saved: {prediction_path.as_posix()}')
        return losses, test_x, actual, prediction




if __name__ == '__main__':
    Transformer('basic').run()
    Transformer('encoder').run()
    Transformer('decoder').run()
    Transformer('encoder_decoder').run()
