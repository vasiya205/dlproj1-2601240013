"""Tiny nanoGPT-style railway track patch generator (non_defective and defective)."""
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
import torch
from torch import nn
import torch.nn.functional as F


# My two classes. These must match the folder names inside dataset/train and dataset/test.
# Label 0 = non_defective (railway track is OK), label 1 = defective (track has a fault).
CLASSES = ["non_defective", "defective"]


class NanoGPT(nn.Module):
    """A tiny causal Transformer that predicts the next image-patch token."""

    def __init__(self):
        super().__init__()
        self.token = nn.Embedding(10, 16)  # 8 brightness levels + 2 class prompts
        self.position = nn.Embedding(16, 16)
        self.block = nn.TransformerEncoderLayer(16, 2, 32, dropout=0, batch_first=True)
        self.output = nn.Linear(16, 8)  # Predict one of 8 brightness levels

    def forward(self, tokens):
        x = self.token(tokens) + self.position(torch.arange(tokens.size(1)))
        mask = torch.triu(torch.ones(tokens.size(1), tokens.size(1)), diagonal=1).bool()
        return self.output(self.block(x, src_mask=mask))  # Causal attention

    @staticmethod
    def load(folder, split):
        sequences, prompts = [], []
        for name, prompt in zip(CLASSES, (8, 9)):
            for path in sorted((Path(folder) / split / name).glob('*.png')):
                image = Image.open(path).convert('L').resize((28, 28))
                pixels = torch.tensor(np.asarray(image).copy(), dtype=torch.float32)[None, None] / 255
                patches = F.avg_pool2d(pixels, 7).flatten()  # 4×4 grid = 16 patches
                sequences.append((patches * 7).round().long().clamp(0, 7))
                prompts.append(prompt)
        if not sequences:
            raise FileNotFoundError(f'No PNG files found inside {folder}/{split}')
        return torch.stack(sequences), torch.tensor(prompts)

    @torch.no_grad()
    def generate(self, prompt):
        self.eval()
        tokens = torch.tensor([[prompt]])  # 8 prompts non_defective; 9 prompts defective
        for _ in range(16):
            predicted = self(tokens).argmax(-1)[:, -1:]
            tokens = torch.cat([tokens, predicted], dim=1)
        return tokens[0, 1:]  # 16 generated patch values

    def run(self, folder='dataset'):
        # Store nanoGPT output images for the Django results page.
        output_dir = Path('media') / 'nanogpt'
        output_dir.mkdir(parents=True, exist_ok=True)

        train_patches, train_prompts = self.load(folder, 'train')
        test_patches, test_prompts = self.load(folder, 'test')
        inputs = torch.cat([train_prompts[:, None], train_patches[:, :-1]], dim=1)
        optimizer = torch.optim.Adam(self.parameters(), lr=0.01)
        losses = []
        for epoch in range(5):
            self.train()
            optimizer.zero_grad()
            loss = F.cross_entropy(self(inputs).reshape(-1, 8), train_patches.reshape(-1))
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
            print(f'Epoch {epoch+1}: next-patch loss = {loss.item():.4f}')

        # Show one held-out example and the image generated from its class prompt.
        generated = self.generate(int(test_prompts[0]))
        def view(patches):
            return np.kron(patches.reshape(4, 4).numpy() / 7, np.ones((7, 7)))

        fig, axes = plt.subplots(1, 3, figsize=(9, 3))
        axes[0].plot(range(1, 6), losses, marker='o')
        axes[0].set(xlabel='Epoch', ylabel='Loss', title='Next-patch training loss')
        axes[1].imshow(view(test_patches[0]), cmap='gray', vmin=0, vmax=1)
        axes[1].set_title('Test image (patch view)')
        axes[2].imshow(view(generated), cmap='gray', vmin=0, vmax=1)
        axes[2].set_title('Generated patch sequence')
        for ax in axes[1:]:
            ax.axis('off')
        plt.tight_layout()
        fig.savefig(output_dir / 'generation.png', dpi=150)
        plt.close(fig)
        print('Saved: media/nanogpt/generation.png')
        print(f'Class prompt: {CLASSES[0] if test_prompts[0] == 8 else CLASSES[1]}')
        print('Generated 16 patch tokens:', generated.tolist())
        print('This demonstrates next-token generation; it is not a classifier.')


if __name__ == '__main__':
    torch.manual_seed(7)
    NanoGPT().run()
