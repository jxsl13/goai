"""Regenerate the test vectors with Transformers 5.27.1 and NumPy 2.5.5."""
from pathlib import Path
import numpy as np
from transformers import WhisperFeatureExtractor

root = Path(__file__).parent
# Deterministic PCM with a quiet interval and a partial final hop.
i = np.arange(1733, dtype=np.int64)
pcm = (((i * 733 + i * i * 19) % 65536) - 32768).astype(np.float32) / 32768
pcm[340:1040] = 0
for bins in (80, 128):
    extractor = WhisperFeatureExtractor(feature_size=bins)
    features = extractor(pcm, sampling_rate=16000, padding=False, truncation=False,
                         return_tensors="np").input_features[0]
    assert features.shape == (bins, 10)
    features.astype("<f4").tofile(root / f"whisper{bins}.f32")
