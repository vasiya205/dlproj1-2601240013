from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")  # Create PNG graphs without opening desktop plot windows.
import matplotlib.pyplot as plt
from PIL import Image

# My two classes. These must match the folder names inside dataset/train and dataset/test.
# Label 0 = non_defective (railway track is OK), label 1 = defective (track has a fault).
CLASSES = ["non_defective", "defective"]


class Preprocessing:
    def __init__(self, folder="dataset"):
        self.folder = Path(folder)

    def run(self):
        # Save graphs in the project's media folder for Django to display.
        output_dir = Path("media") / "preprocessing"
        output_dir.mkdir(parents=True, exist_ok=True)

        # Read each image and its class label from the train/test folders.
        data = {}
        raw_example = None  # One original image (0-255) to show normalization.
        for split in ("train", "test"):
            images, labels = [], []
            for label, name in enumerate(CLASSES):
                class_folder = self.folder / split / name
                files = sorted(class_folder.glob("*.png"))
                if not files:
                    raise FileNotFoundError(f"No PNG images found in {class_folder}")
                for file in files:
                    # Railway images are 224x224 colour: convert to grayscale and resize to 28x28.
                    image = np.array(Image.open(file).convert("L").resize((28, 28)), dtype=np.float32)
                    if raw_example is None:
                        raw_example = image
                    images.append(image / 255.0)  # Normalize pixel values to 0–1.
                    labels.append(label)
            data[split] = (np.array(images), np.array(labels))
            counts = ", ".join(f"{name}: {labels.count(i)}" for i, name in enumerate(CLASSES))
            print(f"{split.title()}: {len(images)} images, {counts}")

        # Display the actual 16 training and 4 testing images.
        fig, axes = plt.subplots(4, 5, figsize=(10, 8))
        all_items = [(s, img, lab) for s in ("train", "test")
                     for img, lab in zip(*data[s])]
        for ax, (split, image, label) in zip(axes.flat, all_items):
            ax.imshow(image, cmap="gray", vmin=0, vmax=1)
            ax.set_title(f"{split}: {CLASSES[label]}", fontsize=8)
            ax.axis("off")
        for ax in list(axes.flat)[len(all_items):]:
            ax.axis("off")  # Hide empty boxes if fewer than 20 images.
        plt.suptitle("Railway Track Images: Training and Testing (28x28 grayscale)")
        plt.tight_layout()
        fig.savefig(output_dir / "images.png", dpi=150)
        plt.close(fig)
        print(f"Saved: {(output_dir / 'images.png').as_posix()}")

        # Show class counts and how normalization changes pixel values.
        fig, axes = plt.subplots(1, 2, figsize=(9, 3.2))
        x = np.arange(2)
        axes[0].bar(x - .2, [sum(data["train"][1] == c) for c in (0, 1)], .4, label="Train")
        axes[0].bar(x + .2, [sum(data["test"][1] == c) for c in (0, 1)], .4, label="Test")
        axes[0].set_xticks(x, CLASSES)
        axes[0].set_title("Images per Class")
        axes[0].legend()
        axes[1].hist(raw_example.ravel(), bins=20, alpha=.5, label="Before (0–255)")
        axes[1].hist((raw_example / 255.0).ravel(), bins=20, alpha=.5, label="After (0–1)")
        axes[1].set_title("Pixel Normalization")
        axes[1].legend(fontsize=7)
        plt.tight_layout()
        fig.savefig(output_dir / "analysis.png", dpi=150)
        plt.close(fig)
        print(f"Saved: {(output_dir / 'analysis.png').as_posix()}")
        return data


if __name__ == "__main__":
    Preprocessing().run()
