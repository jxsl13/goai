//go:build darwin && cgo

package metal

import (
	"fmt"
	"math"
	"slices"
	"strings"
	"testing"

	"github.com/jxsl13/goai/backend"
)

func TestQ8KVAttention(t *testing.T) {
	if !Available() || !strings.HasPrefix(DeviceName(), "Apple") {
		t.Skip("requires Apple Metal")
	}
	const (
		dim     = 64
		heads   = 8
		kvHeads = 2
		keys    = 257
		width   = dim * kvHeads
		stride  = width + 8
	)
	cache := func() *q8KVBuffer {
		b, err := (Backend{}).NewDecodeQ8KVBuffer(keys * width)
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(b.Release)
		got := b.(*q8KVBuffer)
		if got.Len() != keys*width || got.ByteLen() != keys*width*34/32 {
			t.Fatalf("Q8 cache stores %d bytes for %d values", got.ByteLen(), got.Len())
		}
		return got
	}
	buffer := func(data []float32) *DeviceBuffer {
		b, err := NewDeviceBufferF32(data)
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(b.Release)
		return b
	}
	keyCache, valueCache := cache(), cache()
	keyData, valueData := make([]float32, keys*stride), make([]float32, keys*stride)
	for row := range keys {
		for feature := range width {
			i := row*stride + feature
			// Use exactly representable scales and include ±127 in each block.
			blockScale := float32(int(1)<<(feature/32)) / 512
			keyData[i] = float32((row*19+feature*47)%255-127) * blockScale
			valueData[i] = float32((row*31+feature*23)%255-127) * blockScale
			if feature%32 == 0 {
				keyData[i], valueData[i] = 127*blockScale, -127*blockScale
			}
		}
	}
	k, v := buffer(keyData), buffer(valueData)
	r, err := NewRecorder()
	if err != nil {
		t.Fatal(err)
	}
	defer r.Free()
	m := decodeRecorder{r}
	const split = 17
	if err := m.PackQ8KVPair(k, 0, stride, v, 0, stride, keyCache, valueCache, 0, width, split, width); err != nil {
		t.Fatal(err)
	}
	if err := m.PackQ8KVPair(k, split*stride, stride, v, split*stride, stride,
		keyCache, valueCache, split*width, width, keys-split, width); err != nil {
		t.Fatal(err)
	}
	if err := r.Finish(); err != nil {
		t.Fatal(err)
	}

	for _, rows := range []int{1, 3, 32, 33} {
		t.Run(fmt.Sprint(rows), func(t *testing.T) {
			query := make([]float32, rows*heads*dim)
			for i := range query {
				query[i] = float32((i*71)%251-125) / 256
			}
			x, out := buffer(query), buffer(make([]float32, len(query)))
			profiled := strings.HasPrefix(DeviceName(), "Apple M2") && rows >= 32 && RecorderProfilingAvailable()
			var rec *Recorder
			var err error
			if profiled {
				rec, err = NewProfilingRecorder(8)
			} else {
				rec, err = NewRecorder()
			}
			if err != nil {
				t.Fatal(err)
			}
			defer rec.Free()
			const scale = 0.125
			if err := (decodeRecorder{rec}).MHAQ8KV(x, keyCache, valueCache, out, rows, keys, heads, kvHeads, scale); err != nil {
				t.Fatal(err)
			}
			if err := rec.Finish(); err != nil {
				t.Fatal(err)
			}
			if profiled {
				profile, err := rec.Profile()
				if err != nil {
					t.Fatal(err)
				}
				if !slices.ContainsFunc(profile.Events, func(e backend.RecorderProfileEvent) bool {
					return e.Label == "mha.q8kv.flash_mm"
				}) {
					t.Fatalf("Q8 FlashMM route missing from %v", profile.Events)
				}
			}
			got := make([]float32, len(query))
			if err := out.DownloadF32(got); err != nil {
				t.Fatal(err)
			}
			for row := range rows {
				for head := range heads {
					kv := head / (heads / kvHeads)
					qOffset := (row*heads + head) * dim
					var sum [dim]float64
					var mass float64
					for j := 0; j < keys-rows+row+1; j++ {
						base := j*stride + kv*dim
						var score float64
						for d := range dim {
							score += float64(query[qOffset+d]) * float64(keyData[base+d])
						}
						weight := math.Exp(scale * score)
						mass += weight
						for d := range dim {
							sum[d] += weight * float64(valueData[base+d])
						}
					}
					for d := range dim {
						want := sum[d] / mass
						if diff := math.Abs(float64(got[qOffset+d]) - want); math.IsNaN(diff) || diff > 2e-6 {
							t.Fatalf("row %d head %d feature %d: got %g want %g", row, head, d, got[qOffset+d], want)
						}
					}
				}
			}
		})
	}
}
