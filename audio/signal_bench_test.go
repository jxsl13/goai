package audio

import (
	"fmt"
	"testing"
)

func BenchmarkResample(b *testing.B) {
	for _, rate := range []int{8000, 16000, 22050, 44100, 48000, 96000, 192000, 44101} {
		for _, ms := range []int{20, 1000} {
			x := waveform(rate * ms / 1000)
			b.Run(fmt.Sprintf("%dHz/%dms", rate, ms), func(b *testing.B) {
				b.ReportAllocs()
				for b.Loop() {
					if _, err := Resample(x, rate); err != nil {
						b.Fatal(err)
					}
				}
			})
		}
	}
}
func BenchmarkPCM16(b *testing.B) {
	for _, channels := range []int{1, 2} {
		x := make([]byte, SampleRate*2*channels)
		for i := range x {
			x[i] = byte(i * 83)
		}
		b.Run(fmt.Sprintf("%dch", channels), func(b *testing.B) {
			b.ReportAllocs()
			for b.Loop() {
				if _, err := DecodePCM16(x, SampleRate, channels); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}

func BenchmarkResampleCold(b *testing.B) {
	for _, rate := range []int{8000, 22050, 44100, 48000, 96000, 192000, 44101} {
		x := waveform(rate)
		b.Run(fmt.Sprintf("%dHz", rate), func(b *testing.B) {
			b.ReportAllocs()
			for b.Loop() {
				bankCache.Lock()
				clear(bankCache.entries[:])
				bankCache.Unlock()
				if _, err := Resample(x, rate); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}

func BenchmarkPaddedMel(b *testing.B) {
	samples := waveform(30 * SampleRate)
	clear(samples[3*SampleRate:])
	b.ReportAllocs()
	for b.Loop() {
		if _, err := WhisperLogMel(samples, 128); err != nil {
			b.Fatal(err)
		}
	}
}
