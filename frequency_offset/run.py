"""How does a frequency offset affect networks trained on I/Q, spectrograms, or both?

    python run.py --seeds 5

Writes results.json and robust.png in this folder.
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn

from signals import CLASSES, make_dataset

HERE = Path(__file__).parent
OFFSETS = (0, 0.01, 0.02, 0.03, 0.04, 0.05)  # fraction of the sample rate
TRAINING = {"none": 0.0, "random": 0.05}     # largest offset in the training data
INPUTS = {"iq": "Raw I/Q", "spec": "Spectrogram", "both": "Both"}
COLORS = {"iq": "#1f77b4", "spec": "#2a9d5c", "both": "#d95f02"}
DEVICE = torch.device("cuda" if torch.cuda.is_available()
                      else "mps" if torch.backends.mps.is_available() else "cpu")
WINDOW = torch.hann_window(128, device=DEVICE)


def to_tensor(x):
    """Complex (N, L) array to a real (N, 2, L) tensor."""
    return torch.view_as_real(torch.from_numpy(x)).permute(0, 2, 1).contiguous().to(DEVICE)


def spectrogram(x):
    s = torch.stft(torch.complex(x[:, 0], x[:, 1]), 128, 32, window=WINDOW,
                   center=False, return_complex=True, onesided=False)
    s = torch.log(torch.fft.fftshift(s.real**2 + s.imag**2, 1) + 1e-3)
    s = (s - s.mean((1, 2), keepdim=True)) / s.std((1, 2), keepdim=True)
    return s[:, None]


def block1d(i, o, k):
    return nn.Sequential(nn.Conv1d(i, o, k, padding=k // 2), nn.BatchNorm1d(o), nn.ReLU(), nn.MaxPool1d(2))


def block2d(i, o):
    return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(), nn.MaxPool2d(2))


class Net(nn.Module):
    def __init__(self, inputs):
        super().__init__()
        self.inputs = inputs
        features = 0
        if inputs != "spec":
            self.time = nn.Sequential(block1d(2, 32, 15), block1d(32, 48, 9), block1d(48, 64, 7),
                                      block1d(64, 96, 5), block1d(96, 96, 3))
            features += 192
        if inputs != "iq":
            self.freq = nn.Sequential(block2d(1, 16), block2d(16, 32), block2d(32, 64))
            features += 128
        self.head = nn.Sequential(nn.Dropout(0.2), nn.Linear(features, 64), nn.ReLU(),
                                  nn.Linear(64, len(CLASSES)))

    def forward(self, x):
        f = []
        if self.inputs != "spec":
            z = self.time(x)
            f += [z.mean(2), z.amax(2)]
        if self.inputs != "iq":
            z = self.freq(spectrogram(x))
            f += [z.mean((2, 3)), z.amax((2, 3))]
        return self.head(torch.cat(f, 1))


def train(inputs, x, y, seed, epochs, batch=256):
    torch.manual_seed(seed)
    net = Net(inputs).to(DEVICE)
    steps = len(x) // batch
    opt = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 4e-3, epochs * steps)
    for _ in range(epochs):
        net.train()
        order = torch.randperm(len(x), device=DEVICE)
        for i in range(steps):
            j = order[i * batch:(i + 1) * batch]
            opt.zero_grad()
            nn.functional.cross_entropy(net(x[j]), y[j]).backward()
            opt.step()
            sched.step()
    return net.eval()


@torch.no_grad()
def accuracy(net, x, y):
    pred = torch.cat([net(x[i:i + 1000]).argmax(1) for i in range(0, len(x), 1000)])
    return float((pred.cpu().numpy() == y).mean())


def plot(results):
    plt.rcParams.update({"font.size": 12})
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8), sharey=True, constrained_layout=True)
    titles = ("Trained with no frequency offset", "Trained with random offsets")
    percent = np.array(OFFSETS) * 100
    for ax, training, title in zip(axes, TRAINING, titles):
        for inputs, name in INPUTS.items():
            a = 100 * np.array(results[f"{training}/{inputs}"])
            ax.fill_between(percent, a.min(0), a.max(0), color=COLORS[inputs], alpha=0.15, lw=0)
            ax.plot(percent, a.mean(0), "o-", color=COLORS[inputs], lw=2.3, ms=5, label=name)
        ax.axhline(100 / len(CLASSES), color="#888", ls=":", lw=1.2)
        ax.set(title=title, xlabel="Frequency offset (% of sample rate)", ylim=(0, 103))
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].text(0.05, 18.5, "guessing", color="#666", fontsize=10)
    axes[0].set_ylabel("Test accuracy (%)")
    axes[1].legend(frameon=False, loc="lower right", bbox_to_anchor=(1, 0.2))
    fig.savefig(HERE / "robust.png", dpi=140)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--seeds", type=int, default=5, help="number of training runs")
    p.add_argument("--epochs", type=int, default=8)
    p.add_argument("--train", type=int, default=24000, help="training signals")
    p.add_argument("--test", type=int, default=3000, help="test signals at each offset")
    args = p.parse_args()

    tests = []
    for i, f in enumerate(OFFSETS):
        x, y, _ = make_dataset(args.test, 400 + i, fixed_offset=f)
        tests.append((to_tensor(x), y))

    results = {}
    for k, (training, max_offset) in enumerate(TRAINING.items()):
        x, y, _ = make_dataset(args.train, 100 + k, max_offset=max_offset)
        x, y = to_tensor(x), torch.from_numpy(y).to(DEVICE)
        for inputs in INPUTS:
            runs = []
            for seed in range(args.seeds):
                net = train(inputs, x, y, seed, args.epochs)
                runs.append([accuracy(net, *t) for t in tests])
            results[f"{training}/{inputs}"] = runs
            print(f"train offsets: {training:6s} input: {inputs:4s} accuracy %:",
                  np.round(100 * np.mean(runs, 0), 1), flush=True)

    (HERE / "results.json").write_text(json.dumps({"offsets": OFFSETS, "accuracy": results}, indent=1))
    plot(results)


if __name__ == "__main__":
    main()
