//go:build darwin && cgo

package metal_test

import (
	"fmt"
	"math"
	"slices"
	"testing"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/backend/gpudecode"
	"github.com/jxsl13/goai/backend/metal"
	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/tensor"
)

// MLX4 expert banks, as converted from an MLX checkpoint of a routed model,
// run through the indexed expert kernels: each row adds the softmax-weighted
// SwiGLU outputs of its top experts to the residual. The reference computes
// the same sum from the dequantized weights in float64, for one decode row
// and short prompts. From 32 rows the experts' rows are grouped into one
// product per projection (moe.grouped_mm), which must agree as well.
func TestMetalMLX4Experts(t *testing.T) {
	if !metal.Available() {
		t.Skip("requires Metal")
	}
	for _, shape := range []struct{ dim, hidden int }{{256, 192}, {320, 128}, {640, 576}, {2048, 512}} {
		dim, hidden := shape.dim, shape.hidden
		const count, topK = 8, 3
		seed := 0.0
		matrix := func(rows, cols int) ([]byte, []float32) {
			seed++
			values := make([]float64, rows*cols)
			for i := range values {
				values[i] = 0.2*math.Sin(seed*1.7+0.37*float64(i)+0.011*float64(i*i%101)) + 0.05*math.Cos(seed+0.003*float64(i))
			}
			data, err := gguf.Quantize(tensor.FromFloat64(tensor.Shape{rows, cols}, values), gguf.MLX4)
			if err != nil {
				t.Fatal(err)
			}
			decoded, err := gguf.Dequantize(data, gguf.MLX4, rows*cols)
			if err != nil {
				t.Fatal(err)
			}
			return data, decoded.Storage().F32()
		}
		experts := make([]gpudecode.MoEExpert, count)
		var gates, ups, downs [count][]float32
		for e := range experts {
			var g, u, d []byte
			g, gates[e] = matrix(hidden, dim)
			u, ups[e] = matrix(hidden, dim)
			d, downs[e] = matrix(dim, hidden)
			experts[e] = gpudecode.MoEExpert{Gate: g, Up: u, Down: d}
		}
		dev := metal.Backend{}
		bank, err := dev.UploadDecodeMoEExperts(experts, dim, hidden, uint32(gguf.MLX4), uint32(gguf.MLX4))
		if err != nil {
			t.Fatal(err)
		}
		batches := []int{1, 3, 17, 40}
		if dim == 256 {
			batches = append(batches, 32, 33)
		}
		for _, rows := range batches {
			t.Run(fmt.Sprintf("dim%d_hidden%d_rows%d", dim, hidden, rows), func(t *testing.T) {
				x := make([]float32, rows*dim)
				for i := range x {
					x[i] = float32(math.Sin(0.13*float64(i)) + 0.2)
				}
				scores := make([]float32, rows*count)
				for i := range scores {
					scores[i] = float32(math.Sin(0.71*float64(i)+0.4)) * 2
				}
				// Force all short tile lengths in the same dispatch as larger
				// experts. Four hot experts take the remaining assignments.
				if rows == 32 || rows == 33 {
					counts := []int{1, 3, 7, 8}
					if rows == 33 {
						counts = []int{2, 4, 5, 6}
					}
					for r := range rows {
						for i := range 3 {
							scores[r*count+4+(r+i)%4] += 5
						}
					}
					row := 0
					for expert, slots := range counts {
						for range slots {
							scores[row*count+expert] += 10
							row++
						}
					}
				}
				residual := make([]float32, rows*dim)
				for i := range residual {
					residual[i] = float32(i%7) - 3
				}
				want := make([]float64, len(residual))
				for r := range rows {
					s := scores[r*count : (r+1)*count]
					order := []int{0, 1, 2, 3, 4, 5, 6, 7}
					slices.SortStableFunc(order, func(a, b int) int { return -cmpF(s[a], s[b]) })
					var total float64
					for _, e := range order[:topK] {
						total += math.Exp(float64(s[e] - s[order[0]]))
					}
					xr := x[r*dim : (r+1)*dim]
					for i := range dim {
						want[r*dim+i] = float64(residual[r*dim+i])
					}
					for _, e := range order[:topK] {
						weight := math.Exp(float64(s[e]-s[order[0]])) / total
						act := make([]float64, hidden)
						for h := range hidden {
							var g, u float64
							for i, v := range xr {
								g += float64(v) * float64(gates[e][h*dim+i])
								u += float64(v) * float64(ups[e][h*dim+i])
							}
							act[h] = g / (1 + math.Exp(-g)) * u
						}
						for i := range dim {
							var d float64
							for h, a := range act {
								d += a * float64(downs[e][i*hidden+h])
							}
							want[r*dim+i] += weight * d
						}
					}
				}
				input, logits, out := profileBuffer(t, x), profileBuffer(t, scores), profileBuffer(t, residual)
				var profile backend.RecorderProfile
				var rec gpudecode.Recorder
				var err error
				if metal.RecorderProfilingAvailable() {
					rec, err = dev.NewDecodeProfilingRecorder(32, &profile)
				} else {
					rec, err = dev.NewDecodeRecorder()
				}
				if err != nil {
					t.Fatal(err)
				}
				err = rec.(gpudecode.MoERecorder).MoEAdd(input, logits, out, nil, bank, rows, topK, false, false, 1)
				if err == nil {
					err = rec.Finish()
				}
				rec.Free()
				if err != nil {
					t.Fatal(err)
				}
				if len(profile.Events) > 0 {
					grouped := 0
					for _, event := range profile.Events {
						if event.Label == "moe.grouped_mm" {
							grouped++
						}
					}
					if want := map[bool]int{true: 3}[rows >= 32]; grouped != want {
						t.Fatalf("%d grouped projections, want %d", grouped, want)
					}
				}
				got := make([]float32, len(residual))
				if err := out.DownloadF32(got); err != nil {
					t.Fatal(err)
				}
				for r := range rows {
					scale := 1.0
					for _, v := range want[r*dim : (r+1)*dim] {
						scale = max(scale, math.Abs(v))
					}
					for i := range dim {
						if d := math.Abs(float64(got[r*dim+i]) - want[r*dim+i]); !(d <= 2e-5*scale) {
							t.Fatalf("row %d channel %d: got %g, want %g", r, i, got[r*dim+i], want[r*dim+i])
						}
					}
				}
			})
		}
		_ = bank.Close()
	}
}

func cmpF(a, b float32) int {
	switch {
	case a < b:
		return -1
	case a > b:
		return 1
	}
	return 0
}

// Rotate the eight selected experts through a 256-expert bank. Repeating
// a single route would allow the weights to stay hot between dispatches.
func BenchmarkIndexedMLX4Experts(b *testing.B) {
	if !metal.Available() {
		b.Skip("requires Metal")
	}
	const dim, hidden, count, topK = 2048, 512, 256, 8
	data, err := gguf.Quantize(tensor.FromFloat64(tensor.Shape{hidden, dim}, qmRand(dim*hidden, 83)), gguf.MLX4)
	if err != nil {
		b.Fatal(err)
	}
	experts := make([]gpudecode.MoEExpert, count)
	for i := range experts {
		experts[i] = gpudecode.MoEExpert{Gate: data, Up: data, Down: data}
	}
	dev := metal.Backend{}
	bank, err := dev.UploadDecodeMoEExperts(experts, dim, hidden, uint32(gguf.MLX4), uint32(gguf.MLX4))
	if err != nil {
		b.Fatal(err)
	}
	defer bank.Close()
	for _, rows := range []int{1, 8, 24} {
		b.Run(fmt.Sprintf("rows=%d", rows), func(b *testing.B) {
			input := make([]float32, dim*rows)
			for i := range input {
				input[i] = float32(math.Sin(.27 * float64(i)))
			}
			x := profileBuffer(b, input)
			out := profileBuffer(b, make([]float32, len(input)))
			var routes [count / topK]gpudecode.Buffer
			for i := range routes {
				scores := make([]float32, rows*count)
				for row := range rows {
					for j := range topK {
						scores[row*count+(i*topK+row*7+j)%count] = float32(j + 1)
					}
				}
				routes[i] = profileBuffer(b, scores)
			}
			for b.Loop() {
				r, err := dev.NewDecodeRecorder()
				if err != nil {
					b.Fatal(err)
				}
				for _, logits := range routes {
					if err = r.(gpudecode.MoERecorder).MoEAdd(x, logits, out, nil, bank, rows, topK, false, false, 1); err != nil {
						break
					}
				}
				if err == nil {
					err = r.Finish()
				}
				r.Free()
				if err != nil {
					b.Fatal(err)
				}
			}
			b.ReportMetric(float64(b.Elapsed().Microseconds())/float64(b.N*len(routes)), "µs/layer")
		})
	}
}
