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
For Qwen3-ASR, pass the samples directly to `Qwen3Projector.Project`.
It computes the features and projects them into the text embedding space.

## Reusing decode buffers

For successive independent clips, pass the previous result as the
destination. Both `DecodeWAVInto` and `DecodePCM16Into` write from the
beginning and allocate a new result if capacity is insufficient.

```go
var samples []float32
for _, clip := range clips {
    var err error
    samples, err = audio.DecodeWAVInto(samples, clip)
    if err != nil {
        return err
    }
    consume(samples)
}
```

Consume or copy the output before reusing its storage. Input bytes
must be disjoint from the destination. An error may leave the buffer
partially written.

For mono float32 input, `audio.ResampleInto(dst, samples, rate)`
uses the same capacity rule. Keep input and destination separate.
At 16 kHz, `ResampleInto` copies into the destination while `Resample`
returns the original slice.

## Reusing log-mel output

For repeated clips, allocate one float32 buffer sized for the largest
clip and pass it to `WhisperLogMelInto`. A 30-second 16 kHz clip has
3000 complete frames. The returned tensor shares the destination when
capacity is sufficient, so finish using it before the next extraction.
Keep the samples separate from the destination.

```go
dst := make([]float32, 128*3000)
for _, samples := range clips {
    features, err := audio.WhisperLogMelInto(dst, samples, 128)
    if err != nil {
        return err
    }
    consume(features)
}
```

## Resampling and feature benchmarks

On M2 Pro, the one-worker median for a ten-second 48 kHz clip
with nine seconds of trailing zeros fell from 1.61 to 0.205 ms.
A dense one-second 48 kHz clip took about 2% longer on repeat.
[Silent spans, cold filters, reusable output and dense controls](../internal/benchcompare/leadership/evidence/m2-resample-spans-20270101/README.md).

For 44101 Hz input, the ARM64 resampler reduced a one-second dense
conversion from 1004 to 417 µs at one worker. In a separate comparison
soxr HQ led at one worker, while GoAI took 109 µs versus 313 µs at
twelve workers. The filters differ.
[Variable filter timings, numerical checks and cache cost](../internal/benchcompare/leadership/evidence/m2-resample-variable-20270101/README.md).

On Apple M2 Pro, the December 30 measurements showed warm 20 ms
resampling 1.42–4.91× faster than soxr HQ across six rates. For one-second
clips, soxr was faster at 8 and 44.1 kHz. GoAI reuses up to 12 MiB of
filter coefficients across calls. The cache holds no recording data.

[Cold and warm timings, filter differences, log-mel accuracy and reproduction](../internal/benchcompare/leadership/evidence/m2-signal-20261230/README.md)

Sharing filters across matching windows reduced one-second 44.1 kHz
conversion from 147 to 71 µs in a longer 12-worker repeat on M2 Pro.
In the external comparison GoAI led soxr HQ on 23 of 24 cases at
that worker limit. The one-second 8 kHz case still favored soxr.
The two implementations use different filters.

[Window grouping, timing logs and sample comparisons](../internal/benchcompare/leadership/evidence/m2-resample-periods-20261231/README.md)

On December 31 the 30-second broadband benchmark at 128 bins fell
from 2.45 to 1.19 ms on the same M2 Pro with 12 workers. The new
path computes power directly from the packed transform and uses a
short logarithm series with a fallback near float32 rounding boundaries.
In that run, the PyTorch backend of WhisperFeatureExtractor led on the
full 30-second tone mixture with one worker.

[Log-mel timing logs, independent comparisons and numerical errors](../internal/benchcompare/leadership/evidence/m2-mel-20261231/README.md)

With four-frame filtering and the ARM64 FFT, the 30-second tone
mixture at 128 bands took 3.11 ms with one worker against 4.22 ms
for Hugging Face PyTorch. At a 12-worker limit the same case took
0.73 ms against 2.31 ms. All 18 exported feature cases matched
the previous Go implementation byte for byte.

[FFT and filter benchmarks, error bounds and reproduction](../internal/benchcompare/leadership/evidence/m2-frames-20261231/README.md)

## Earlier verification on Apple M2 Pro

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

## Qwen3-ASR transcription

Open the speech projector with `audio.OpenQwen3Projector` and call
`Project(ctx, samples)` on 16 kHz mono samples. It uses three stride-two
convolutions per 100 mel frames, resets positions in each chunk, attends
within 800-frame windows and removes the last chunk's padded outputs.
It shares the GGUF projection and transformer layers in `internal/mmproj`
with the vision encoders. The speech encoder uses exact GELU. Matrix
operations go through the selected backend, with host-side windowing,
convolution lowering and activation functions.

Pass the returned rows between the text prefix ending in
`<|audio_start|>` and the suffix starting with `<|audio_end|>` to
`QuantLlama.GenerateWithEmbeddings` or `gpu.GenerateWithEmbeddings`.
The GPU path requires a dense contiguous decoder. The Qwen3-ASR GGUF
uses the qwen3vl architecture with no DeepStack layers and scalar
positions across all rotary axes. Other qwen3vl variants are rejected.

### Checkpoint parity

The two files are from [ggml-org/Qwen3-ASR-0.6B-GGUF](https://huggingface.co/ggml-org/Qwen3-ASR-0.6B-GGUF/tree/b98bf4381df3b400b929dcaff0dc83b6dafe221b).

| Environment variable | File | SHA-256 |
| --- | --- | --- |
| GOAI_ASR_MODEL | Qwen3-ASR-0.6B-Q8_0.gguf | `05c9e10cecb37f6fc0cac0e786195dba82f12c15021f0b8a09473dbf3b6f090d` |
| GOAI_ASR_PROJECTOR | mmproj-Qwen3-ASR-0.6B-BF16.gguf | `64b9f36d7696ef6bab23c57350b96eaf076b0bfac10e1d431c160f5e0be66407` |
| GOAI_ASR_WAV | jfk.wav | See the recording above |

Set these variables to the local file paths, then run:

```sh
go test ./nlp/gpu -run '^TestQwen3ASRCheckpoint$' -count=1 -v
go test -tags vulkan ./nlp/gpu -run '^TestQwen3ASRCheckpoint$' -count=1 -v
llama-mtmd-cli -m "$GOAI_ASR_MODEL" --mmproj "$GOAI_ASR_PROJECTOR" \
  --audio "$GOAI_ASR_WAV" -p '<__media__>' --temp 0 -n 80 -c 2048
```

With Go 1.27.5 on M2 Pro the 11-second recording produced 104 + 39
audio rows of width 1,024. CPU, Metal and Vulkan (MoltenVK) all matched
the 30 greedy IDs including the end marker from
[llama.cpp b13375](https://github.com/ggml-org/llama.cpp/releases/tag/b13375).
The reference CLI was also compiled against the same release libraries
with a print of each sampled ID before stop handling. The integration
test checks those IDs directly. This checks one clip and model pair.
