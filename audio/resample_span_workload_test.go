package audio

import (
	"encoding/binary"
	"os"
	"path/filepath"
	"testing"
)

type resampleSpanCase struct {
	name    string
	rate, n int
	layout  string
}

var resampleSpanCases = []resampleSpanCase{
	{"voice", 8000, 8000, "dense"},
	{"studio", 48000, 48000, "dense"},
	{"music", 44100, 44100, "dense"},
	{"rounded", 44101, 44101, "dense"},
	{"near8", 8001, 8001, "dense"},
	{"near16", 15999, 15999, "dense"},
	{"near48", 48001, 48001, "dense"},
	{"near96", 95999, 95999, "dense"},
	{"near192", 191999, 191999, "dense"},
	{"irregular", 37373, 37373, "dense"},
	{"fractional", 44101, 4177, "dense"},
	{"short", 44100, 882, "dense"},
	{"tail", 48000, 480000, "tail"},
	{"lead", 44100, 441000, "lead"},
	{"gaps", 48000, 480000, "gaps"},
	{"middle", 8000, 80000, "middle"},
	{"silent", 44100, 441000, "silent"},
	{"impulses", 44101, 441010, "impulses"},
	{"long", 48000, 480000, "dense"},
}

func (c resampleSpanCase) data() []float32 {
	x := waveform(c.n)
	switch c.layout {
	case "tail":
		clear(x[c.n/10:])
	case "lead":
		clear(x[:9*c.n/10])
	case "middle":
		clear(x[:c.n/3])
		clear(x[c.n/2:])
	case "gaps":
		for i := 0; i < c.n; i += c.rate {
			clear(x[i : i+c.rate*3/4])
		}
	case "silent":
		clear(x)
	case "impulses":
		clear(x)
		for i := 7; i < len(x); i += c.rate / 2 {
			x[i] = .75
		}
	}
	return x
}

func BenchmarkResampleSpans(b *testing.B) {
	for _, c := range resampleSpanCases {
		x := c.data()
		b.Run(c.name, func(b *testing.B) {
			for b.Loop() {
				if _, err := Resample(x, c.rate); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}

func TestExportResampleSpans(t *testing.T) {
	dir := os.Getenv("GOAI_RESAMPLE_SPANS")
	if dir == "" {
		t.Skip("set GOAI_RESAMPLE_SPANS to export")
	}
	for _, c := range resampleSpanCases {
		x := c.data()
		y, err := Resample(x, c.rate)
		if err != nil {
			t.Fatal(err)
		}
		f, err := os.Create(filepath.Join(dir, c.name+".bin"))
		if err != nil {
			t.Fatal(err)
		}
		for _, v := range []any{[]int64{int64(c.rate), int64(c.n)}, x, y} {
			if err := binary.Write(f, binary.LittleEndian, v); err != nil {
				t.Fatal(err)
			}
		}
		if err := f.Close(); err != nil {
			t.Fatal(err)
		}
	}
}
