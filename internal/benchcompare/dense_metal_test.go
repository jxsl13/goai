//go:build darwin && cgo

package benchcompare

import (
	"crypto/sha256"
	"encoding/binary"
	"encoding/csv"
	"fmt"
	"os"
	"path/filepath"
	"strconv"
	"testing"
	"time"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/backend/metal"
	"github.com/jxsl13/goai/tensor"
)

// TestMetalDenseMatMulCampaign shares its shapes and deterministic float32
// inputs with testdata/bench_m2_dense.py. Each result gets a full digest.
func TestMetalDenseMatMulCampaign(t *testing.T) {
	out := os.Getenv("GOAI_DENSE_MATMUL_CSV")
	if testing.Short() || out == "" {
		t.Skip("set GOAI_DENSE_MATMUL_CSV to run the comparison")
	}
	if !metal.Available() {
		t.Fatal("requires Metal")
	}
	path := os.Getenv("GOAI_DENSE_SHAPES")
	if path == "" {
		path = filepath.Join("..", "..", "testdata", "m2_dense_shapes.csv")
	}
	f, err := os.Open(path)
	if err != nil {
		t.Fatal(err)
	}
	shapes, err := csv.NewReader(f).ReadAll()
	f.Close()
	if err != nil {
		t.Fatal(err)
	}
	ctx := backend.NewContext().WithBackend(metal.Backend{})
	records := [][]string{{"rows", "inner", "columns", "boundary", "sample", "ns_per_product", "sha256"}}
	for _, s := range shapes[1:] {
		dim := func(v string) int {
			n, e := strconv.Atoi(v)
			if e != nil || n < 1 {
				t.Fatalf("invalid shape %v", s)
			}
			return n
		}
		m, k, n := dim(s[0]), dim(s[1]), dim(s[2])
		rotate, err := strconv.ParseBool(s[3])
		if err != nil {
			t.Fatal(err)
		}
		t.Run(fmt.Sprintf("%dx%dx%d", m, k, n), func(t *testing.T) {
			values := func(count int, seed uint32) []float32 {
				x := make([]float32, count)
				for i := range x {
					v := (uint32(i) + seed) * 2654435761
					v = (v ^ (v >> 16)) * 2246822519
					x[i] = float32(int((v>>17)&127)-64) / 128
				}
				return x
			}
			buffer := func(data []float32) *metal.DeviceBuffer {
				t.Helper()
				b, err := metal.NewDeviceBufferF32(data)
				if err != nil {
					t.Fatal(err)
				}
				t.Cleanup(b.Release)
				return b
			}
			x, w := values(m*k, 13), values(k*n, 29)
			host := []*tensor.Tensor{tensor.FromFloat32(tensor.Shape{m, k}, x), tensor.FromFloat32(tensor.Shape{k, n}, w)}
			a := buffer(x)
			weights := []*metal.DeviceBuffer{buffer(w)}
			result := make([]float32, m*n)
			dst := buffer(result)
			modes := []string{"host", "sync", "queue"}
			if rotate {
				modes = append(modes, "rotating")
				for i := 1; i < 8; i++ {
					weights = append(weights, buffer(values(k*n, uint32(29+i))))
				}
			}
			for _, mode := range modes {
				reps := 1
				if mode == "queue" || mode == "rotating" {
					reps = 16
					if m >= 2048 {
						reps = 4
					}
				}
				run := func() int64 {
					start := time.Now()
					if mode == "host" {
						out, err := backend.Execute(ctx, backend.OpMatMul, host, nil)
						if err != nil {
							t.Fatal(err)
						}
						result = out[0].Storage().F32()
					} else {
						r, err := metal.NewRecorder()
						if err != nil {
							t.Fatal(err)
						}
						for i := range reps {
							b := weights[0]
							if mode == "rotating" {
								b = weights[i%len(weights)]
							}
							if err := r.MatMul(a, b, dst, m, k, n); err != nil {
								r.Free()
								t.Fatal(err)
							}
						}
						err = r.Finish()
						r.Free()
						if err != nil {
							t.Fatal(err)
						}
					}
					return time.Since(start).Nanoseconds() / int64(reps)
				}
				start := time.Now()
				for i := 0; i < 3 || time.Since(start) < 75*time.Millisecond; i++ {
					run()
				}
				var ns [9]int64
				for i := range ns {
					ns[i] = run()
				}
				if mode != "host" {
					if err := dst.DownloadF32(result); err != nil {
						t.Fatal(err)
					}
				}
				h := sha256.New()
				if err := binary.Write(h, binary.LittleEndian, result); err != nil {
					t.Fatal(err)
				}
				digest := fmt.Sprintf("%x", h.Sum(nil))
				for i, v := range ns {
					records = append(records, []string{s[0], s[1], s[2], mode, strconv.Itoa(i + 1), strconv.FormatInt(v, 10), digest})
				}
			}
		})
	}
	if t.Failed() {
		return
	}
	f, err = os.Create(out)
	if err != nil {
		t.Fatal(err)
	}
	err = csv.NewWriter(f).WriteAll(records)
	closeErr := f.Close()
	if err != nil {
		t.Fatal(err)
	}
	if closeErr != nil {
		t.Fatal(closeErr)
	}
}
