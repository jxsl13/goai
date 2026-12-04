package cpu_test

import (
	"crypto/sha256"
	"encoding/binary"
	"encoding/csv"
	"fmt"
	"os"
	"runtime"
	"strconv"
	"testing"
	"time"

	"github.com/jxsl13/goai/autograd"
	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/tensor"
)

// TestF64TransposeCampaign is the Go worker for testdata/bench_cpu_f64.py.
// The backward cases run a recorded forward and request both matrix gradients.
func TestF64TransposeCampaign(t *testing.T) {
	dest := os.Getenv("GOAI_CPU_F64_CSV")
	if dest == "" || testing.Short() {
		t.Skip("set GOAI_CPU_F64_CSV for a timed comparison")
	}
	check := func(err error) {
		if err != nil {
			t.Helper()
			t.Fatal(err)
		}
	}
	f, err := os.Open(os.Getenv("GOAI_CPU_F64_SHAPES"))
	check(err)
	shapes, err := csv.NewReader(f).ReadAll()
	f.Close()
	check(err)
	name := backend.Name(os.Getenv("GOAI_CPU_MATMUL_BACKEND"))
	if name == "" {
		name = backend.CPU
	}
	dtype := tensor.F64
	if os.Getenv("GOAI_CPU_MATMUL_DTYPE") == "f32" {
		dtype = tensor.F32
	}
	engine, ok := backend.Get(name)
	if !ok {
		t.Fatalf("backend %q unavailable", name)
	}
	ctx := backend.NewContext().WithBackend(engine)
	if os.Getenv("GOAI_CPU_MATMUL_ROUTE") == "1" {
		ctx = ctx.WithBackend(backend.Reference()).WithOpBackend(backend.OpMatMul, name)
	}
	rows := [][]string{{"case", "sample", "ns_per_call", "go_bytes_per_call", "sha256"}}
	for _, s := range shapes[1:] {
		t.Run(s[0], func(t *testing.T) {
			dim := func(v string) int {
				n, e := strconv.Atoi(v)
				if e != nil || n < 1 {
					t.Fatalf("invalid shape: %v", s)
				}
				return n
			}
			m, k, n := dim(s[2]), dim(s[3]), dim(s[4])
			makeInput := func(r, c int, seed uint32) *tensor.Tensor {
				x := tensor.New(dtype, tensor.Shape{r, c})
				for i := range x.Numel() {
					v := (uint32(i) + seed) * 2654435761
					v = (v ^ (v >> 16)) * 2246822519
					value := float64(2*(int((v>>17)&127)-64)+1) / 256
					if dtype == tensor.F64 {
						x.Storage().F64()[i] = value
					} else {
						x.Storage().F32()[i] = float32(value)
					}
				}
				return x
			}
			var a, b *tensor.Tensor
			if s[5] == "tt" {
				a, err = makeInput(k, m, 13).Transpose(0, 1)
				check(err)
			} else {
				a = makeInput(m, k, 13)
			}
			if s[5] == "nn" {
				b = makeInput(k, n, 14)
			} else {
				if s[6] == "true" {
					b = makeInput(n+2, k+5, 14)
					b, err = b.Slice(0, 1, n+1)
					check(err)
					b, err = b.Slice(1, 2, k+2)
					check(err)
				} else {
					b = makeInput(n, k, 14)
				}
				b, err = b.Transpose(0, 1)
				check(err)
			}
			ins := []*tensor.Tensor{a, b}
			dst := []*tensor.Tensor{tensor.New(dtype, tensor.Shape{m, n})}
			var result []*tensor.Tensor
			var run func()
			switch s[1] {
			case "allocate":
				run = func() { var e error; result, e = backend.Execute(ctx, backend.OpMatMul, ins, nil); check(e) }
			case "reuse":
				result = dst
				run = func() { check(backend.ExecuteInto(ctx, backend.OpMatMul, ins, dst, nil)) }
			case "backward":
				grad := makeInput(m, n, 15)
				run = func() {
					tape := autograd.NewTapeOn(engine)
					y, e := backend.Execute(tape.Context(), backend.OpMatMul, ins, nil)
					check(e)
					check(tape.BackwardGrad(y[0], grad))
					result = []*tensor.Tensor{y[0], tape.Grad(a), tape.Grad(b)}
				}
			default:
				t.Fatalf("unknown operation %q", s[1])
			}
			start := time.Now()
			warm := 0
			for warm < 2 || time.Since(start) < 20*time.Millisecond {
				run()
				warm++
			}
			batch := max(1, int(float64(3*time.Millisecond)*float64(warm)/float64(time.Since(start))))
			var ns [5]int64
			var before, after runtime.MemStats
			runtime.ReadMemStats(&before)
			for i := range ns {
				begin := time.Now()
				for range batch {
					run()
				}
				ns[i] = time.Since(begin).Nanoseconds() / int64(batch)
			}
			total := batch * len(ns)
			runtime.ReadMemStats(&after)
			bytes := float64(after.TotalAlloc-before.TotalAlloc) / float64(total)
			h := sha256.New()
			for _, y := range result {
				z := y.Contiguous()
				if dtype == tensor.F64 {
					check(binary.Write(h, binary.LittleEndian, z.Storage().F64()[:z.Numel()]))
				} else {
					check(binary.Write(h, binary.LittleEndian, z.Storage().F32()[:z.Numel()]))
				}
			}
			digest := fmt.Sprintf("%x", h.Sum(nil))
			for i, v := range ns {
				rows = append(rows, []string{s[0], strconv.Itoa(i + 1), strconv.FormatInt(v, 10), strconv.FormatFloat(bytes, 'f', 1, 64), digest})
			}
		})
	}
	if t.Failed() {
		return
	}
	f, err = os.Create(dest)
	check(err)
	err = csv.NewWriter(f).WriteAll(rows)
	closeErr := f.Close()
	check(err)
	check(closeErr)
}
