# M.Tech DL Project – Railway Track Fault Image Classification

| Item | Details |
|---|---|
| Student | PATHAN VASIYA |
| Registration No. | 2601240013 |
| Degree | M.Tech – Cyber Security |
| Dataset No. | 15 |
| Project title | Railway Track Fault Image Classification |
| Kaggle dataset | Railway Track Fault Detection Resized (224 x 224) |
| Kaggle URL | https://www.kaggle.com/datasets/gpiosenka/railway-track-fault-detection-resized-224-x-224 |
| Class 1 (label 0) | non_defective |
| Class 2 (label 1) | defective |
| Images | 10 per class: 8 train + 2 test (16 train, 4 test in total) |

## What the project does
A Django website with one preprocessing module and 12 deep learning models (PyTorch).
Every image is converted to 28 x 28 grayscale and normalized to 0–1. Each model trains
for at most 5 epochs and saves its graphs in `media/<model-name>/`.

| # | Module | What it does |
|---|---|---|
| 1 | preprocessing | Reads the 20 images, resizes to 28x28 grayscale, normalizes, shows counts |
| 2 | perceptron | One neuron: 784 pixels -> 1 output |
| 3 | mlp | 784 -> 16 hidden (ReLU) -> 1 |
| 4 | cnn | Convolution + pooling; compares activations, init, optimizers, dropout, L2, clipping, augmentation |
| 5 | resnet | Small CNN with a skip (shortcut) connection |
| 6 | efficientnet | MBConv block: expansion, depthwise conv, squeeze-excitation |
| 7 | convnext | Depthwise 7x7 conv, GroupNorm, GELU, residual |
| 8 | vit | Vision Transformer: 16 patches of 7x7 + self-attention |
| 9 | rnn | Image read as 28 rows; simple / bidirectional / stacked RNN |
| 10 | lstm | Same three variants with LSTM |
| 11 | gru | Same three variants with GRU |
| 12 | transformer | basic / encoder / decoder / encoder_decoder variants |
| 13 | nanogpt | Patch generator (next-token prediction), not a classifier |

## How to run
1. Install Python 3.11 and `pip install -r requirements.txt`
2. Put the 20 images in `dataset/train/<class>` and `dataset/test/<class>` (not uploaded to GitHub because of the dataset licence)
3. Double-click `run.bat`, or run `.\.venv\Scripts\python.exe manage.py runserver` and open http://127.0.0.1:8000/

Note: only 4 test images are used, so accuracy is for classroom demonstration only.
