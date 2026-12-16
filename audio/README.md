# Speech preprocessing

`audio.DecodeWAV` reads a RIFF/WAVE recording. For raw little-endian
signed 16-bit samples use `audio.DecodePCM16` with the source rate and
channel count. Both return mono samples at 16 kHz. If mono float32
samples are already available, `audio.Resample` accepts rates from
8 to 192 kHz and returns the input unchanged at 16 kHz.

```go
samples, err := audio.DecodeWAV(data)
if err != nil {
    return err
}
features, err := audio.WhisperLogMel(samples, 128)
if err != nil {
    return err
}
```

The feature tensor has shape [mel bins, frames] with one frame per
complete 160 samples. Choose 80 or 128 bins from the model's preprocessor
configuration. This matches the unpadded Whisper transform. Apply any
model-specific padding before the transform and windowing afterwards.
The package currently ends at features. A speech tower and a projector
are needed to turn them into language-model embeddings.

## Verification on Apple M2 Pro

Go 1.27.5, 12 logical CPUs. The fixed 400-point transform uses two
radix-five stages and 8-point FFTs. It agrees with the general Bluestein
transform within 1e-10 on 20 deterministic random windows. The synthetic
test includes silence, reflected edges and a partial final hop. Rebuild
the two small reference arrays with `python audio/testdata/generate.py`
using Transformers 5.27.1 and NumPy 2.5.5 without PyTorch.

For real speech, the [whisper.cpp JFK sample](https://github.com/ggml-org/whisper.cpp/blob/b0a11594aec50892a02cd8d129eee2dfe93a8bb8/samples/jfk.wav)
has SHA-256 `59dfb9a4acb36fe2a2affc14bacbee2920ff435cb13cc314a08c13f66ba7860e`.
The 176,000 mono PCM samples yield 1,100 frames. Maximum absolute error
against WhisperFeatureExtractor with padding and truncation disabled
was 1.20e-7 or less across all values in both shapes. Median elapsed
times over ten calls after one warm-up, excluding WAV decoding, were:

| Bins | GoAI | Transformers NumPy |
| --- | ---: | ---: |
| 80 | 1.57 ms | 6.21 ms |
| 128 | 1.53 ms | 6.57 ms |

Run `go test ./audio -bench WhisperLogMel -benchmem -count=3` for the
synthetic benchmark. The 30-second input took 3.17 ms at 80 bins and
3.77 ms at 128 bins (medians), with six allocations per call. Initial
general FFT measurements were 11.37 and 11.89 ms respectively.

Resampling uses a Blackman-windowed sinc filter with zero extension.
Against soxr 1.2.0 HQ on one second of 440 Hz and 1,900 Hz tones with
amplitudes 0.5 and 0.25, RMS differences were 1.33e-4 at 8 kHz, 2.09e-5
at 44.1 kHz and 2.07e-5 at 48 kHz. Filter responses differ near the
clip boundaries. The largest absolute difference was 0.00274.
