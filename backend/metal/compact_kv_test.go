//go:build darwin && cgo

package metal

import (
	"fmt"
	"math"
	"slices"
	"strings"
	"testing"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/backend/gpudecode"
)

func TestCompactKVAttentionWidths(t *testing.T) {
	if !Available() || !strings.HasPrefix(DeviceName(), "Apple") {
		t.Skip("requires Apple Metal")
	}
	for _, dim := range []int{64, 96, 128, 256} {
		for _, byteCache := range []bool{false, true} {
			mode := "f16"
			if byteCache {
				mode = "q8"
			}
			t.Run(fmt.Sprintf("%s/dk%d", mode, dim), func(t *testing.T) { checkCompactKVAttention(t, dim, byteCache, false) })
		}
	}
}

func TestCompactKVGroupedHeadReuse(t *testing.T) {
	if !Available() || !strings.HasPrefix(DeviceName(), "Apple M2") {
		t.Skip("requires M2 Metal")
	}
	t.Run("128", func(t *testing.T) { checkCompactKVAttention(t, 128, false, true) })
	if DeviceName() == "Apple M2 Pro" {
		t.Run("256", func(t *testing.T) { checkCompactKVAttention(t, 256, false, true) })
	}
}

func TestCompactKVQ8LongDecode(t *testing.T) {
	if !Available() || DeviceName() != "Apple M2 Pro" {
		t.Skip("requires M2 Pro split Q8 attention")
	}
	checkCompactKVAttention(t, 256, true, true)
}

func checkCompactKVAttention(t *testing.T, dim int, byteCache, grouped bool) {
	t.Helper()
	heads, kvHeads, keys := 4, 1, 257
	longQ8 := grouped && byteCache
	if longQ8 {
		heads, kvHeads, keys = 16, 4, 16387
	} else if grouped {
		heads, kvHeads, keys = 32, 4, 2051
		if dim == 256 {
			heads, kvHeads = 16, 2
		}
	}
	width := dim * kvHeads
	stride := width + 8
	cache := func() gpudecode.Buffer {
		var b gpudecode.Buffer
		var err error
		wantBytes := keys * width * 2
		if byteCache {
			b, err = (Backend{}).NewDecodeQ8KVBuffer(keys * width)
			wantBytes = keys * width * 34 / 32
		} else {
			b, err = NewDeviceBufferF16Zeros(keys * width)
		}
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(b.Release)
		got := b.(interface {
			Len() int
			ByteLen() int
		})
		if got.Len() != keys*width || got.ByteLen() != wantBytes {
			t.Fatalf("cache stores %d bytes for %d values, want %d bytes", got.ByteLen(), got.Len(), wantBytes)
		}
		return b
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
			blockScale := float32(int(1)<<((feature/32)%4)) / 512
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
	pack := func(first, rows int) error {
		if byteCache {
			return m.PackQ8KVPair(k, first*stride, stride, v, first*stride, stride,
				keyCache, valueCache, first*width, width, rows, width)
		}
		return m.Copy2DF32ToF16Pair(k, first*stride, stride,
			v, first*stride, stride, keyCache, first*width, width, valueCache, first*width, width, rows, width)
	}
	for _, part := range [][2]int{{0, split}, {split, keys - split}} {
		if err := pack(part[0], part[1]); err != nil {
			t.Fatal(err)
		}
	}
	if err := r.Finish(); err != nil {
		t.Fatal(err)
	}

	shapes := [][2]int{{1, keys}, {3, keys}, {32, keys}, {33, keys}, {64, keys}, {65, keys}}
	if longQ8 {
		shapes = [][2]int{{1, 4095}, {1, 4097}, {1, 8193}, {1, keys}}
	} else if grouped {
		shapes = [][2]int{{1, 511}, {1, 513}, {1, keys}, {3, 511}, {3, 513}, {8, keys}, {16, keys}, {17, 513}}
		if dim == 256 {
			shapes = [][2]int{{1, keys}, {2, 513}, {2, 1024}, {4, 511}, {4, 512}, {8, keys}, {16, keys}, {17, 513}}
		}
	} else if !byteCache && dim != 64 {
		shapes = append(shapes, [2]int{3, 1})
	}
	for _, shape := range shapes {
		rows, prefix := shape[0], shape[1]
		t.Run(fmt.Sprintf("%dx%d", rows, prefix), func(t *testing.T) {
			query := make([]float32, rows*heads*dim)
			for i := range query {
				query[i] = float32((i*71)%251-125) / 256
			}
			qoff := 0
			data := query
			if !byteCache && dim != 64 && (rows < 32 || rows == 33) {
				qoff = 1
				data = append([]float32{19}, query...)
			}
			x, out := buffer(data), buffer(make([]float32, len(query)))
			profiled := strings.HasPrefix(DeviceName(), "Apple M2") && (grouped || rows >= 32) && RecorderProfilingAvailable()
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
			if byteCache {
				err = (decodeRecorder{rec}).MHAQ8KV(x, keyCache, valueCache, out, rows, prefix, heads, kvHeads, dim, scale)
			} else {
				err = rec.MHAF16KVAt(x, keyCache.(*DeviceBuffer), valueCache.(*DeviceBuffer), out,
					qoff, rows, prefix, heads*dim, heads, kvHeads, dim, 1, 0, scale)
			}
			if err != nil {
				t.Fatal(err)
			}
			if err := rec.Finish(); err != nil {
				t.Fatal(err)
			}
			if profiled && (grouped || (qoff == 0 && (byteCache || dim != 64))) {
				profile, err := rec.Profile()
				if err != nil {
					t.Fatal(err)
				}
				label := "mha.q8kv.flash_mm"
				if !byteCache {
					label = "mha.f16kv.flash_mm"
				}
				if longQ8 {
					label = "mha.q8kv"
					if prefix >= 4096 {
						label = "mha.q8kv.split"
					}
				} else if grouped {
					label = "mha.f16kv.wide"
					paired := prefix >= 512 && rows <= 16
					if dim == 256 {
						paired = paired && rows >= 4
					}
					if paired {
						label = "mha.f16kv.gqa"
					}
				}
				if !slices.ContainsFunc(profile.Events, func(e backend.RecorderProfileEvent) bool {
					return e.Label == label
				}) {
					t.Fatalf("attention route %s missing from %v", label, profile.Events)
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
					var sum [256]float64
					var mass float64
					for j := 0; j < prefix-rows+row+1; j++ {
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
					if mass == 0 {
						mass = 1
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
