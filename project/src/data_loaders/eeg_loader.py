# src/data_loaders/eeg_loader.py
import os
import numpy as np
from scipy.signal import welch
from scipy.integrate import simps
from scipy.stats import skew, kurtosis
import mne

DEFAULT_FS = 173.61
BANDS = {'delta': (0.5,4), 'theta': (4,8), 'alpha': (8,13), 'beta': (13,30), 'gamma': (30,45)}

def bandpower(psd, freqs, fmin, fmax):
    idx = np.logical_and(freqs >= fmin, freqs <= fmax)
    return simps(psd[idx], dx=freqs[1]-freqs[0])

def compute_basic_features(signal, fs=DEFAULT_FS):
    feat = []
    feat += [np.mean(signal), np.std(signal), np.min(signal), np.max(signal),
             np.median(signal), np.sqrt(np.mean(signal**2)), skew(signal), kurtosis(signal)]
    freqs, psd = welch(signal, fs=fs, nperseg=512)
    total_power = simps(psd, dx=freqs[1]-freqs[0])
    for fmin,fmax in BANDS.values():
        bp = bandpower(psd, freqs, fmin, fmax)
        feat.append(bp)
        feat.append(bp / (total_power + 1e-12))
    return np.array(feat, dtype=float)

def load_bonn(path, label_mapping='A_vs_E'):
    """Load Bonn dataset: path contains txt files named like 'A01.txt' etc."""
    files = [f for f in os.listdir(path) if f.lower().endswith('.txt')]
    X, y, meta = [], [], []
    for fname in files:
        letter = fname[0].upper()
        arr = np.loadtxt(os.path.join(path, fname))
        X.append(compute_basic_features(arr))
        if label_mapping == 'A_vs_E':
            lab = 0 if letter in ['A','B'] else 1 if letter == 'E' else 0
        else:
            lab = ord(letter)-ord('A')
        y.append(lab)
        meta.append(fname)
    return np.vstack(X), np.array(y), meta

def load_edf_folder(edf_folder, sfreq=None):
    """Load multi-channel EDFs (e.g., CHB-MIT). Returns per-record aggregated features."""
    files = [os.path.join(edf_folder,f) for f in os.listdir(edf_folder) if f.lower().endswith('.edf')]
    X, y, meta = [], [], []
    for fpath in files:
        raw = mne.io.read_raw_edf(fpath, preload=True, verbose=False)
        data = raw.get_data()  # shape channels x samples
        # average across channels or compute per-channel then average
        feat_channels = [compute_basic_features(ch, fs=raw.info['sfreq']) for ch in data]
        feat = np.mean(feat_channels, axis=0)
        X.append(feat)
        # label extraction depends on your dataset naming; placeholder:
        y.append(0)
        meta.append(os.path.basename(fpath))
    return np.vstack(X), np.array(y), meta
