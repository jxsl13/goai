package audio

import (
	"encoding/binary"
	"math"
	"math/rand/v2"
	"os"
	"path/filepath"
	"testing"
)

type wavCase struct {
	name                               string
	kind, bits, channels, rate, frames int
}

var wavCases = []wavCase{
	{"u8mono", 1, 8, 1, 16000, 16000},
	{"u8stereo", 1, 8, 2, 16000, 16000},
	{"s16mono", 1, 16, 1, 16000, 16000},
	{"s16stereo", 1, 16, 2, 16000, 16000},
	{"s24mono", 1, 24, 1, 16000, 16000},
	{"s24stereo", 1, 24, 2, 16000, 16000},
	{"s32mono", 1, 32, 1, 16000, 16000},
	{"s32stereo", 1, 32, 2, 16000, 16000},
	{"floatmono", 3, 32, 1, 16000, 16000},
	{"floatstereo", 3, 32, 2, 16000, 16000},
	{"surround", 1, 24, 6, 16000, 16000},
	{"short", 1, 24, 2, 16000, 321},
	{"long", 1, 24, 2, 16000, 480000},
	{"capture", 1, 16, 2, 48000, 48000},
	{"studio", 1, 24, 2, 48000, 48000},
	{"music", 3, 32, 2, 44100, 44100},
}

func (c wavCase) data() []byte {
	r := rand.New(rand.NewPCG(19, 311))
	pcm := make([]byte, c.channels*c.frames*(c.bits/8))
	if c.kind == 3 {
		for i := 0; i < len(pcm); i += 4 {
			little.PutUint32(pcm[i:], math.Float32bits(r.Float32()*2-1))
		}
	} else {
		for i := range pcm {
			pcm[i] = byte(r.Uint32())
		}
	}
	return wave(c.kind, c.bits, c.channels, c.rate, pcm)
}

func BenchmarkDecodeWAV(b *testing.B) {
	for _, c := range wavCases {
		data := c.data()
		b.Run(c.name, func(b *testing.B) {
			for b.Loop() {
				if _, err := DecodeWAV(data); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}

func TestExportDecodeWAV(t *testing.T) {
	dir := os.Getenv("GOAI_WAV_DIR")
	if dir == "" {
		t.Skip("set GOAI_WAV_DIR for comparisons")
	}
	for _, c := range wavCases {
		data := c.data()
		samples, err := DecodeWAV(data)
		if err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(filepath.Join(dir, c.name+".wav"), data, 0600); err != nil {
			t.Fatal(err)
		}
		f, err := os.Create(filepath.Join(dir, c.name+".f32"))
		if err != nil {
			t.Fatal(err)
		}
		if err := binary.Write(f, binary.LittleEndian, samples); err != nil {
			t.Fatal(err)
		}
		if err := f.Close(); err != nil {
			t.Fatal(err)
		}
	}
}
