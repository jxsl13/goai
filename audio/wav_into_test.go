package audio

import (
	"fmt"
	"math"
	"math/rand/v2"
	"slices"
	"sync"
	"testing"
)

func ExampleDecodeWAVInto() {
	dst := make([]float32, 0, 16000)
	recording := wave(1, 8, 1, 16000, []byte{0, 128, 192})
	samples, err := DecodeWAVInto(dst, recording)
	fmt.Println(samples, err)
	// Output: [-1 0 0.5] <nil>
}

func ExampleDecodePCM16Into() {
	dst := make([]float32, 0, 16000)
	samples, err := DecodePCM16Into(dst, []byte{0, 64, 0, 0}, 16000, 1)
	fmt.Println(samples, err)
	// Output: [0.5 0] <nil>
}

func BenchmarkDecodeWAVInto(b *testing.B) {
	for _, c := range wavCases {
		data := c.data()
		dst := make([]float32, 0, (c.frames*SampleRate+c.rate/2)/c.rate)
		b.Run(c.name, func(b *testing.B) {
			for b.Loop() {
				if _, err := DecodeWAVInto(dst, data); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}

func TestWAVConversionOrder(t *testing.T) {
	rng := rand.New(rand.NewPCG(45, 99))
	for _, format := range [][2]int{{1, 8}, {1, 16}, {1, 24}, {1, 32}, {3, 32}} {
		kind, bits := format[0], format[1]
		width := bits / 8
		for _, ch := range []int{1, 2, 3, 6, 9} {
			for n := 1; n <= 51; n++ {
				pcm := make([]byte, n*ch*width+1)[1:]
				for i := range pcm {
					pcm[i] = byte(rng.Uint32())
				}
				if kind == 3 {
					values := []float32{0, math.Float32frombits(1 << 31), math.MaxFloat32, math.MaxFloat32, -math.MaxFloat32, math.SmallestNonzeroFloat32, -math.SmallestNonzeroFloat32, 0}
					for i := 0; i < n*ch; i++ {
						v := math.Float32frombits(rng.Uint32() & 0xff7fffff)
						if i < len(values) {
							v = values[i]
						}
						little.PutUint32(pcm[i*4:], math.Float32bits(v))
					}
				} else {
					for i := 0; i < min(4, n*ch); i++ {
						clear(pcm[i*width:][:width])
						pcm[(i+1)*width-1] = 128
					}
				}
				data := append([]byte{7}, wave(kind, bits, ch, 16000, pcm)...)[1:]
				dst := make([]float32, n+2)
				dst[0], dst[n+1] = 101, 102
				got, err := DecodeWAVInto(dst[1:1:n+1], data)
				if err != nil || len(got) != n || &got[0] != &dst[1] || dst[0] != 101 || dst[n+1] != 102 {
					t.Fatalf("destination %v/%d/%d: %v", format, ch, n, err)
				}
				for i, v := range got {
					var sum float64
					for j := range ch {
						p := pcm[(i*ch+j)*width:]
						switch {
						case kind == 3:
							sum += float64(math.Float32frombits(little.Uint32(p)))
						case bits == 8:
							sum += float64(int(p[0])-128) / 128
						case bits == 16:
							sum += float64(int16(little.Uint16(p))) / 32768
						case bits == 24:
							sum += float64(int32(p[0])<<8|int32(p[1])<<16|int32(p[2])<<24) / (1 << 31)
						case bits == 32:
							sum += float64(int32(little.Uint32(p))) / (1 << 31)
						}
					}
					want := float32(sum / float64(ch))
					if math.Float32bits(v) != math.Float32bits(want) {
						t.Fatalf("%v/%d/%d sample %d got %g want %g", format, ch, n, i, v, want)
					}
				}
			}
		}
	}
}

func TestWAVIntoResampled(t *testing.T) {
	var wg sync.WaitGroup
	for _, c := range wavCases {
		if c.rate == SampleRate {
			continue
		}
		data := c.data()
		want, err := DecodeWAV(data)
		if err != nil {
			t.Fatal(err)
		}
		keep := slices.Clone(want)
		for range 4 {
			wg.Go(func() {
				dst := make([]float32, len(want)+1)
				for range 4 {
					got, err := DecodeWAVInto(dst[:0], data)
					if err != nil || !slices.Equal(got, keep) || &got[0] != &dst[0] || !slices.Equal(want, keep) {
						t.Errorf("%s reused sample mismatch %v", c.name, err)
						return
					}
					clear(got)
				}
			})
		}
	}
	wg.Wait()
}

func TestWAVFloatInvalid(t *testing.T) {
	for _, ch := range []int{1, 2, 4} {
		for _, v := range []float32{float32(math.Inf(1)), float32(math.NaN())} {
			pcm := make([]byte, 33*ch*4)
			little.PutUint32(pcm[17*ch*4:], math.Float32bits(v))
			if _, err := DecodeWAVInto(nil, wave(3, 32, ch, 16000, pcm)); err == nil || err.Error() != "audio: non-finite sample at 17" {
				t.Fatalf("unexpected error %v", err)
			}
		}
	}
}

func TestPCM16IntoCapacity(t *testing.T) {
	for _, rate := range []int{8000, 16000, 22050, 44100, 48000, 44101, 192000} {
		pcm := make([]byte, 4801*4)
		for i := range pcm {
			pcm[i] = byte(i * 53)
		}
		want, err := DecodePCM16(pcm, rate, 2)
		if err != nil {
			t.Fatal(err)
		}
		n := len(want)
		for _, size := range []int{0, n - 1, n, n + 1} {
			dst := make([]float32, size)
			for i := range dst {
				dst[i] = math.Float32frombits(0x7fc00000)
			}
			got, err := DecodePCM16Into(dst, pcm, rate, 2)
			if err != nil || !slices.Equal(got, want) {
				t.Fatalf("rate %d size %d: %v", rate, size, err)
			}
			if size >= n && &got[0] != &dst[0] {
				t.Fatalf("did not reuse capacity at %d", rate)
			}
			if size > n && !math.IsNaN(float64(dst[n])) {
				t.Fatal("overwrote suffix")
			}
		}
	}
}
