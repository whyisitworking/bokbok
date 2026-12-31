"""Perth, Resemble's watermark, as the library adds it.

The original converts the sound to 32 kHz and back, and changes its loudness there: 2048 points, every 320 samples. The
same frames and frequencies exist at 24 kHz with 1536 points, every 240 samples. So this converts nothing, and adds only
what the mark changes, below 2 kHz.
"""
import torch

RATE, POINTS, HOP, MARKED = 24000, 1536, 240, 128


def mark(encoder: torch.nn.Module, sound: torch.Tensor) -> torch.Tensor:
    """`encoder` is the original's, `watermarker.perth_net.encoder`."""
    window = torch.hann_window(POINTS)
    padded = torch.nn.functional.pad(sound, (0, max(0, POINTS - len(sound))))
    spectrum = torch.stft(padded, POINTS, HOP, window=window, return_complex=True)
    level = (20 * torch.log10((spectrum.abs() * 2048 / POINTS).clip(1e-9)) + 180) / 195
    totals = level.sum(0)
    change = encoder.layers(level[None, :MARKED])[0] * (totals > 0.05 * totals.max())
    added = torch.zeros_like(spectrum)
    added[:MARKED] = spectrum[:MARKED] * (10 ** (change * 195 / 20) - 1)
    return (padded + torch.istft(added, POINTS, HOP, window=window, length=len(padded)))[:len(sound)]
