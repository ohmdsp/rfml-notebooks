"""Simple simulated signals for the frequency offset experiment."""
import numpy as np

CLASSES = ["BPSK", "QPSK", "16QAM", "GFSK", "Chirp", "OFDM"]
LENGTH = 1024  # samples per example


def rrc(sps, alpha, span=8):
    """Root-raised-cosine filter with unit energy."""
    t = np.arange(-span * sps / 2, span * sps / 2 + 1) / sps
    h = np.zeros_like(t)
    for i, x in enumerate(t):
        if abs(x) < 1e-9:
            h[i] = 1 - alpha + 4 * alpha / np.pi
        elif abs(abs(4 * alpha * x) - 1) < 1e-9:
            h[i] = alpha / np.sqrt(2) * (
                (1 + 2 / np.pi) * np.sin(np.pi / 4 / alpha)
                + (1 - 2 / np.pi) * np.cos(np.pi / 4 / alpha)
            )
        else:
            num = np.sin(np.pi * x * (1 - alpha)) + 4 * alpha * x * np.cos(np.pi * x * (1 + alpha))
            h[i] = num / (np.pi * x * (1 - (4 * alpha * x) ** 2))
    return h / np.sqrt((h**2).sum())


FILTERS = {(sps, a): rrc(sps, a) for sps in range(6, 13) for a in (0.25, 0.35)}


def linear_modulation(kind, rng):
    sps = int(rng.integers(6, 13))
    h = FILTERS[sps, (0.25, 0.35)[rng.integers(2)]]
    n = LENGTH // sps + 24
    if kind == "BPSK":
        symbols = rng.choice([-1, 1], n).astype(complex)
    else:
        levels = [-1, 1] if kind == "QPSK" else [-3, -1, 1, 3]
        symbols = rng.choice(levels, n) + 1j * rng.choice(levels, n)
    x = np.zeros(n * sps, complex)
    x[::sps] = symbols
    return np.convolve(x, h)[len(h) + rng.integers(sps):][:LENGTH]


def gfsk(rng):
    sps = int(rng.integers(6, 13))
    n = LENGTH // sps + 12
    t = np.arange(-2 * sps, 2 * sps + 1) / sps
    g = np.exp(-2 * (np.pi * 0.5 * t) ** 2 / np.log(2))
    pulses = np.repeat(rng.choice([-1.0, 1.0], n), sps)
    freq = np.convolve(pulses, g / g.sum())[4 * sps + rng.integers(sps):][:LENGTH]
    return np.exp(1j * np.pi * rng.uniform(0.5, 1) * np.cumsum(freq) / sps)


def chirp(rng):
    bandwidth = rng.uniform(0.08, 0.2)
    period = int(rng.integers(200, 1024))
    t = (np.arange(LENGTH) + rng.integers(period)) % period
    phase = -bandwidth / 2 * t + bandwidth / 2 / period * t * t
    return np.exp(2j * np.pi * phase * rng.choice([-1, 1]))


def ofdm(rng):
    nfft = 256
    k = int(rng.integers(12, 26))    # carriers on each side of DC
    cp = int(rng.integers(16, 64))   # cyclic prefix
    m = LENGTH // (nfft + cp) + 3
    bins = np.r_[1:k + 1, nfft - k:nfft]
    grid = np.zeros((m, nfft), complex)
    grid[:, bins] = rng.choice([-1, 1], (m, 2 * k)) + 1j * rng.choice([-1, 1], (m, 2 * k))
    y = np.fft.ifft(grid)
    return np.c_[y[:, -cp:], y].ravel()[rng.integers(nfft + cp):][:LENGTH]


def clean_signal(label, rng):
    kind = CLASSES[label]
    if kind == "GFSK":
        x = gfsk(rng)
    elif kind == "Chirp":
        x = chirp(rng)
    elif kind == "OFDM":
        x = ofdm(rng)
    else:
        x = linear_modulation(kind, rng)
    return x / np.sqrt(np.mean(abs(x) ** 2))


def make_dataset(n, seed, max_offset=0.0, fixed_offset=None, snr_db=(0, 20)):
    """Return (signals, labels, snrs). Offsets are a fraction of the sample rate.

    max_offset gives each signal a random offset; fixed_offset uses +/- that value.
    """
    rng = np.random.default_rng(seed)
    labels = rng.integers(0, len(CLASSES), n)
    snrs = rng.uniform(*snr_db, n)
    signals = np.empty((n, LENGTH), np.complex64)
    t = np.arange(LENGTH)
    for i in range(n):
        if fixed_offset is None:
            f = rng.uniform(-max_offset, max_offset)
        else:
            f = fixed_offset * rng.choice([-1, 1])
        x = clean_signal(labels[i], rng) * np.exp(1j * (2 * np.pi * f * t + rng.uniform(0, 2 * np.pi)))
        noise = (rng.standard_normal(LENGTH) + 1j * rng.standard_normal(LENGTH)) / np.sqrt(2)
        x = x + 10 ** (-snrs[i] / 20) * noise
        signals[i] = x / np.sqrt(np.mean(abs(x) ** 2))
    return signals, labels, snrs
