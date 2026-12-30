package audio

import (
	"math"
	"slices"
	"testing"
)

func wave(kind, bits, channels, rate int, pcm []byte) []byte {
	data := []byte("RIFF....WAVEJUNK\x01\x00\x00\x00x\x00fmt ")
	format := make([]byte, 16)
	stride := channels * bits / 8
	little.PutUint16(format, uint16(kind))
	little.PutUint16(format[2:], uint16(channels))
	little.PutUint32(format[4:], uint32(rate))
	little.PutUint32(format[8:], uint32(rate*stride))
	little.PutUint16(format[12:], uint16(stride))
	little.PutUint16(format[14:], uint16(bits))
	if kind == 0xfffe {
		format = append(format, 22, 0, byte(bits), 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 16, 0, 128, 0, 0, 170, 0, 56, 155, 113)
	}
	data = little.AppendUint32(data, uint32(len(format)))
	data = append(data, format...)
	data = append(data, "data"...)
	data = little.AppendUint32(data, uint32(len(pcm)))
	data = append(data, pcm...)
	little.PutUint32(data[4:], uint32(len(data)-8))
	return data
}

func TestDecodeWAV(t *testing.T) {
	for _, tc := range []struct {
		kind, bits int
		pcm        []byte
	}{
		{1, 8, []byte{0, 128, 192}},
		{1, 16, []byte{0, 128, 0, 0, 0, 64}},
		{1, 24, []byte{0, 0, 128, 0, 0, 0, 0, 0, 64}},
		{1, 32, []byte{0, 0, 0, 128, 0, 0, 0, 0, 0, 0, 0, 64}},
		{3, 32, []byte{0, 0, 128, 191, 0, 0, 0, 0, 0, 0, 0, 63}},
		{0xfffe, 16, []byte{0, 128, 0, 0, 0, 64}},
	} {
		got, err := DecodeWAV(wave(tc.kind, tc.bits, 1, 16000, tc.pcm))
		if err != nil || !slices.Equal(got, []float32{-1, 0, 0.5}) {
			t.Errorf("%d/%d got %v, %v", tc.kind, tc.bits, got, err)
		}
	}
	stereo, err := DecodeWAV(wave(1, 16, 2, 16000, []byte{0, 128, 0, 64, 0, 64, 0, 64}))
	if err != nil || !slices.Equal(stereo, []float32{-0.25, 0.5}) {
		t.Fatal(stereo, err)
	}
}

func TestDecodePCM16(t *testing.T) {
	pcm := make([]byte, 4800*4)
	for i := range 4800 {
		little.PutUint16(pcm[4*i:], 16384)
	}
	samples, err := DecodePCM16(pcm, 48000, 2)
	if err != nil || len(samples) != 1600 || math.Abs(float64(samples[800])-0.25) > 1e-6 {
		t.Fatal(len(samples), err)
	}
	fromWAV, err := DecodeWAV(wave(1, 16, 2, 48000, pcm))
	if err != nil || !slices.Equal(fromWAV, samples) {
		t.Fatal("WAV and raw PCM differ", err)
	}
	for _, ch := range []int{-1, 0, 1, 1 << 30} {
		if _, err := DecodePCM16(pcm[:3], 16000, ch); err == nil {
			t.Fatalf("accepted partial frame for %d channels", ch)
		}
	}
}

func TestInvalidWAV(t *testing.T) {
	for _, b := range [][]byte{
		nil, []byte("RIFF"), wave(2, 16, 1, 16000, []byte{1, 2}), wave(1, 16, 1, 16000, []byte{1}),
		wave(1, 16, 0, 16000, []byte{1, 2}), wave(1, 16, 1, 0, []byte{1, 2}), wave(3, 32, 1, 16000, []byte{0, 0, 192, 127}),
	} {
		if _, err := DecodeWAV(b); err == nil {
			t.Fatalf("accepted malformed WAV %x", b)
		}
	}
	data := wave(1, 16, 1, 16000, []byte{1, 2})
	for n := range len(data) {
		if _, err := DecodeWAV(data[:n]); err == nil {
			t.Fatalf("accepted truncation at %d", n)
		}
	}
}

func TestResample(t *testing.T) {
	for _, rate := range []int{8000, 16000, 22050, 44100, 48000, 96000, 192000, 44101} {
		samples := make([]float32, rate/10)
		for i := range samples {
			samples[i] = float32(math.Sin(2 * math.Pi * 440 * float64(i) / float64(rate)))
		}
		got, err := Resample(samples, rate)
		if err != nil || len(got) != 1600 {
			t.Fatal(rate, len(got), err)
		}
		for i := 80; i < len(got)-80; i++ {
			if diff := math.Abs(float64(got[i]) - math.Sin(2*math.Pi*440*float64(i)/SampleRate)); !(diff < 1e-4) {
				t.Fatalf("%d Hz sample %d error %g", rate, i, diff)
			}
		}
	}
	// This tone would alias to 4 kHz if we just kept every third sample.
	x := make([]float32, 48000)
	for i := range x {
		x[i] = float32(math.Sin(math.Pi * float64(i) / 2))
	}
	y, err := Resample(x, 48000)
	if err != nil {
		t.Fatal(err)
	}
	for _, v := range y[64 : len(y)-64] {
		if math.Abs(float64(v)) > 1e-4 {
			t.Fatalf("alias amplitude %g", v)
		}
	}
}

func FuzzDecodeWAV(f *testing.F) {
	f.Add(wave(1, 16, 2, 48000, make([]byte, 240)))
	f.Add(wave(0xfffe, 24, 1, 16000, []byte{1, 2, 3}))
	f.Fuzz(func(t *testing.T, data []byte) {
		samples, err := DecodeWAV(data)
		if err == nil && (len(samples) == 0 || len(samples) > 2*len(data)) {
			t.Fatalf("unexpected length %d", len(samples))
		}
	})
}

func TestPCM16Frames(t *testing.T) {
	for _, channels := range []int{1, 2, 3} {
		for n := 1; n <= 35; n++ {
			// Unaligned input, all tail lengths and the two stereo sum extremes.
			pcm := make([]byte, n*channels*2+1)[1:]
			want := make([]float32, n)
			for i := range want {
				sum := 0
				for c := range channels {
					x := int16(i*4711 + c*11939)
					switch i % 9 {
					case 0:
						x = math.MinInt16
					case 1:
						x = math.MaxInt16
					}
					little.PutUint16(pcm[2*(i*channels+c):], uint16(x))
					sum += int(x)
				}
				want[i] = float32(float64(sum) / float64(channels*32768))
			}
			got, err := DecodePCM16(pcm, SampleRate, channels)
			if err != nil || !slices.Equal(got, want) {
				t.Fatalf("channels %d n %d got %v want %v err %v", channels, n, got, want, err)
			}
		}
	}
}
