# RFML Notebooks

Small PyTorch experiments in radio frequency machine learning (RFML). They go with my blog post, [More RFML](https://ohmdsp.github.io/more-rfml/).

| | What it does | Data |
|---|---|---|
| [`MTL_learn.ipynb`](MTL_learn.ipynb) | One network that classifies modulation and signal type from I/Q samples | RadCom (public, download separately) |
| [`cnn_lstm.ipynb`](cnn_lstm.ipynb) | CNN + LSTM on I/Q, with a CNN on the spectrogram, for overlapping signals | Simulated in the notebook |
| [`frequency_offset/`](frequency_offset) | What a frequency offset does to networks trained on I/Q, spectrograms, or both | Simulated in the script |

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

A GPU helps. The code uses CUDA or Apple Metal if it finds one, and the CPU if not. The notebooks run on Linux and macOS.

## Multi-task learning

Based on the first paper below. It uses the authors' RadCom dataset, which is not included here. Download `RadComAWGN.zip` from the [RadarCommDataset](https://github.com/ANDROComputationalSolutions/RadarCommDataset) page and put `RadComAWGN.hdf5` in a folder called `data`. The dataset has its own license (CC BY-NC-SA 4.0).

Over all signal-to-noise ratios from -20 to 18 dB, test accuracy is 76% for modulation and 67% for signal type. From 2 dB up, both are about 99% or better.

![Multi-task accuracy against signal-to-noise ratio](plots/mtl_snr.png)

## I/Q and spectrogram together

Based on the second paper below. It simulates OFDM, MFSK, BPSK, and frequency hopping signals and every mixture of them, for 15 classes.

Test accuracy is 88% at signal-to-noise ratios from -8 to 20 dB. The hardest class is the mix of MFSK, BPSK, and frequency hopping, at 55%. This is from one training run, and the validation accuracy moves around a lot from epoch to epoch, so expect some variation. Training took about 15 minutes on an Apple M2 Ultra.

![Accuracy for each of the 15 classes](plots/cnn_lstm_classes.png)

The signals are simple simulations. A useful next step is to train it without the spectrogram and compare.

## Frequency offset

```bash
cd frequency_offset
python run.py
```

This trains 30 small networks, which took about five minutes on an Apple M2 Ultra.

![Accuracy against frequency offset](frequency_offset/robust.png)

A network trained on raw I/Q with no frequency offset gets 99.7% right, but drops to 36% when the test signals are shifted by 5% of the sample rate. Adding random offsets to the training data fixes it.

Results will vary a little from run to run and between computers.

## References

1. A. Jagannath and J. Jagannath, [Multi-task Learning Approach for Automatic Modulation and Wireless Signal Classification](https://arxiv.org/abs/2101.10254), IEEE International Conference on Communications, 2021.
2. W. Zhang, M. Feng, M. Krunz, and A. Hossein Yazdani Abyaneh, [Signal Detection and Classification in Shared Spectrum: A Deep Learning Approach](https://doi.org/10.1109/INFOCOM42981.2021.9488834), IEEE INFOCOM, 2021.
3. A. Jagannath and J. Jagannath, [Dataset for Modulation Classification and Signal Type Classification for Multi-task and Single Task Learning](https://doi.org/10.1016/j.comnet.2021.108441), Computer Networks, vol. 199, 108441, 2021.

## License and credit

The code is free to use under the [MIT License](LICENSE). Keep the copyright
notice if you copy or adapt it. The RadCom dataset is not part of this repo and
has its own license (CC BY-NC-SA 4.0), which does not allow commercial use.

If this work helps with a paper, report or product, please cite it:

> D. Ohm, "RFML Notebooks," 2026. https://github.com/ohmdsp/rfml-notebooks

Please also cite the papers above for the methods and the dataset.
