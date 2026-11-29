# -*- coding: utf-8 -*-
"""Inspect the propagation plots in Supplementary 4 and the audio in Supplementary 5."""
import subprocess
import numpy as np
from scipy.io import wavfile
from scipy import signal
from pathlib import Path

DATE = next(Path(__file__).resolve().parents[2].glob("*/date/Code2_AfricanPenguins_signal_degradation.R")).parent

# ---- Supplementary 4 ----
s4 = DATE / "Supplementary4_Signal_degradation_estimation.pdf"
text = subprocess.check_output(
    ["pdftotext", "-layout", "-enc", "UTF-8", str(s4), "-"],
    encoding="utf-8",
)
pages = text.split("\f")[:-1]
print(f"== Supplementary 4: {len(pages)} PDF pages ==")
for i, page in enumerate(pages):
    txt = page.strip()
    print(f"\n--- Page {i+1} ---")
    print(txt[:1500] if txt else "(Figure only)")

# Supplementary 5 audio.
print("\n\n== Supplementary 5 audio characteristics ==")
for name in ["flat", "modulated", "two-voice"]:
    files = list(DATE.glob(f"Supplementary5*{name}*.wav"))
    if not files:
        print(f"{name}: File not found"); continue
    p = files[0]
    rate, data = wavfile.read(str(p))
    if data.ndim > 1:
        data = data.mean(axis=1)
    data = data.astype(float)
    dur = len(data) / rate
    # Amplitude envelope from a moving RMS window.
    win = max(int(rate * 0.02), 1)
    rms = np.sqrt(np.convolve(data**2, np.ones(win)/win, mode="same"))
    # Mean amplitude spectrum.
    freqs, _, Sxx = signal.spectrogram(data, fs=rate, nperseg=2048)
    mean_spec = Sxx.mean(axis=1)
    # Amplitude-weighted spectral centroid, peak, and quantiles.
    f = freqs
    w = mean_spec / mean_spec.sum()
    centroid = float((f * w).sum())
    cum = np.cumsum(w)
    q25 = float(f[np.searchsorted(cum, 0.25)])
    q50 = float(f[np.searchsorted(cum, 0.50)])
    q75 = float(f[np.searchsorted(cum, 0.75)])
    fpeak = float(f[np.argmax(mean_spec)])
    # Approximate the pulse rate from the first envelope autocorrelation peak.
    env = rms - rms.mean()
    env /= (env.std() + 1e-9)
    ac = np.correlate(env, env, mode="full")[len(env)-1:]
    ac[:win] = 0
    peak_lag = int(np.argmax(ac[:rate]))
    pulse = rate / peak_lag if peak_lag > 0 else float("nan")
    print(f"\n{name}  ({p.name})")
    print(f"  Sample rate {rate} Hz, duration {dur:.2f} s")
    print(f"  Peak {fpeak:.0f} Hz, Q25/Q50/Q75 = {q25:.0f}/{q50:.0f}/{q75:.0f} Hz, centroid {centroid:.0f} Hz")
    print(f"  Envelope period about {peak_lag/rate*1000:.0f} ms, estimated pulse rate {pulse:.1f} Hz")
