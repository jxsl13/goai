//go:build darwin && cgo

package metal

import (
	"fmt"
	"slices"
	"testing"

	"github.com/jxsl13/goai/internal/bench"
	"github.com/jxsl13/goai/tensor"
)

func TestPrepareMLACacheMatchesSeparateOperations(t *testing.T) {
	if !Available() {
		t.Skip("requires Metal")
	}
	for _, tc := range []struct{ rows, heads, nope, rope, value, rank int }{
		{3, 5, 7, 14, 9, 13},
		{1, 16, 128, 64, 128, 512},
	} {
		t.Run(fmt.Sprintf("%dx%d", tc.rows, tc.heads), func(t *testing.T) {
			const pos int = 2
			const posDiv float32 = 1.25
			qkWidth, kvWidth := tc.nope+tc.rope, tc.nope+tc.value
			qStride, vStride := tc.heads*qkWidth, tc.heads*tc.value
			compressedStride := tc.rank + tc.rope
			cacheRows := pos + tc.rows + 1
			host := func(count int, seed uint64) []float32 {
				return bench.RandF32(tensor.Shape{count}, seed).Storage().F32()
			}
			check := func(err error) {
				t.Helper()
				if err != nil {
					t.Fatal(err)
				}
			}
			buffer := func(values []float32) *DeviceBuffer {
				t.Helper()
				b, err := NewDeviceBufferF32(values)
				check(err)
				t.Cleanup(b.Release)
				return b
			}
			read := func(b *DeviceBuffer, count int) []float32 {
				t.Helper()
				values := make([]float32, count)
				check(b.DownloadF32(values))
				return values
			}
			q := host(tc.rows*qStride, 11)
			compressed := host(tc.rows*compressedStride, 13)
			inv := host(tc.rope/2, 19)
			keys := host(cacheRows*qStride, 23)
			values := host(cacheRows*vStride, 29)
			kv := buffer(host(tc.rows*tc.heads*kvWidth, 31))
			frequencies := buffer(inv)

			controlQ, controlComp := buffer(q), buffer(compressed)
			controlK, controlV := buffer(keys), buffer(values)
			control, err := NewRecorder()
			check(err)
			defer control.Free()
			check(control.RoPEAt(controlComp, frequencies, controlComp, tc.rank, tc.rows, compressedStride, 1, tc.rope, tc.rope/2, pos, posDiv))
			for h := range tc.heads {
				check(control.RoPEAt(controlQ, frequencies, controlQ, h*qkWidth+tc.nope, tc.rows, qStride, 1, tc.rope, tc.rope/2, pos, posDiv))
				check(control.Copy2D(kv, h*kvWidth, tc.heads*kvWidth, controlK, pos*qStride+h*qkWidth, qStride, tc.rows, tc.nope))
				check(control.Copy2D(controlComp, tc.rank, compressedStride, controlK, pos*qStride+h*qkWidth+tc.nope, qStride, tc.rows, tc.rope))
				check(control.Copy2D(kv, h*kvWidth+tc.nope, tc.heads*kvWidth, controlV, pos*vStride+h*tc.value, vStride, tc.rows, tc.value))
			}
			check(control.Finish())

			fusedQ, fusedComp := buffer(q), buffer(compressed)
			fusedK, fusedV := buffer(keys), buffer(values)
			fused, err := NewRecorder()
			check(err)
			defer fused.Free()
			check(fused.prepareMLACache(fusedQ, fusedComp, kv, frequencies, fusedK, fusedV,
				tc.rows, tc.heads, tc.nope, tc.rope, tc.value, tc.rank, pos, posDiv))
			check(fused.Finish())

			for _, result := range []struct {
				name      string
				want, got *DeviceBuffer
				count     int
			}{
				{"query", controlQ, fusedQ, len(q)},
				{"key cache", controlK, fusedK, len(keys)},
				{"value cache", controlV, fusedV, len(values)},
			} {
				want, got := read(result.want, result.count), read(result.got, result.count)
				if !slices.Equal(want, got) {
					for i, value := range want {
						if got[i] != value {
							t.Fatalf("%s[%d]: fused %g, separate %g", result.name, i, got[i], value)
						}
					}
				}
			}
			// Compare every half bit with the independently assembled F32 planes
			// rounded once, including rows on both sides of the write.
			halfRec, err := NewRecorder()
			check(err)
			defer halfRec.Free()
			rounded := func(src *DeviceBuffer, count int) *DeviceBuffer {
				b, err := NewDeviceBufferF16Zeros(count)
				check(err)
				t.Cleanup(b.Release)
				check(halfRec.CopyF32ToF16(src, 0, b, 0, count))
				return b
			}
			halfQ := buffer(q)
			halfK, halfV := rounded(buffer(keys), len(keys)), rounded(buffer(values), len(values))
			wantK, wantV := rounded(controlK, len(keys)), rounded(controlV, len(values))
			if err := halfRec.prepareMLACache(halfQ, fusedComp, kv, frequencies, halfK, controlV,
				tc.rows, tc.heads, tc.nope, tc.rope, tc.value, tc.rank, pos, posDiv); err == nil {
				t.Fatal("accepted different key and value storage types")
			}
			check(halfRec.prepareMLACache(halfQ, fusedComp, kv, frequencies, halfK, halfV,
				tc.rows, tc.heads, tc.nope, tc.rope, tc.value, tc.rank, pos, posDiv))
			check(halfRec.Finish())
			if !slices.Equal(read(controlQ, len(q)), read(halfQ, len(q))) {
				t.Fatal("binary16 cache preparation changed the rotated query")
			}
			for _, pair := range [][2]*DeviceBuffer{{wantK, halfK}, {wantV, halfV}} {
				want, got := make([]byte, pair[0].ByteLen()), make([]byte, pair[1].ByteLen())
				check(pair[0].DownloadBytesRange(0, want))
				check(pair[1].DownloadBytesRange(0, got))
				if !slices.Equal(want, got) {
					t.Fatal("incorrect binary16 cache conversion or write range")
				}
			}

			if !slices.Equal(compressed, read(fusedComp, len(compressed))) {
				t.Fatal("fused preparation changed the compressed projection")
			}
		})
	}
}

// Compare a partial final prefill tile with two scalar dispatches. Both
// reference chunks stay above the split reduction's eight-row limit.
func TestMLAPrefillProducts(t *testing.T) {
	if !RecorderProfilingAvailable() {
		t.Skip("requires Metal timestamp profiling")
	}
	const rows, heads, nope, rope, rank, width, pos = 19, 3, 128, 64, 512, 128, 3
	const stride = rank + rope
	data := func(n int, seed uint64) []float32 { return bench.RandF32(tensor.Shape{n}, seed).Storage().F32() }
	check := func(err error) {
		t.Helper()
		if err != nil {
			t.Fatal(err)
		}
	}
	buffer := func(x []float32) *DeviceBuffer {
		t.Helper()
		b, err := NewDeviceBufferF32(x)
		check(err)
		t.Cleanup(b.Release)
		return b
	}
	q := data(rows*heads*(nope+rope), 11)
	compressed := data(rows*stride, 13)
	latent := data(rows*rank, 17)
	values := data(rows*heads*rank, 19)
	keys := buffer(data(heads*nope*rank, 23))
	weights := buffer(data(heads*rank*width, 29))
	inv := buffer(data(rope/2, 31))
	run := func(start, end int, cache *DeviceBuffer) ([]float32, []float32) {
		t.Helper()
		n := end - start
		queries := make([]float32, n*heads*stride+1)
		out := make([]float32, n*heads*width+1)
		const guard = -1234567
		queries[len(queries)-1], out[len(out)-1] = guard, guard
		qb, ob := buffer(queries), buffer(out)
		r, err := NewProfilingRecorder(8)
		check(err)
		defer r.Free()
		check(r.prepareMLALatents(buffer(q[start*heads*(nope+rope):]), buffer(compressed[start*stride:]),
			buffer(latent[start*rank:]), keys, inv, qb, cache, n, heads, nope, rope, rank, pos+start, 1.25))
		check(r.projectMLALatents(buffer(values[start*heads*rank:]), weights, ob, n, heads, rank, width))
		check(r.Finish())
		p, err := r.Profile()
		check(err)
		if DeviceName() == "Apple M2 Pro" {
			var labels []string
			for _, e := range p.Events {
				labels = append(labels, e.Label)
			}
			want := []string{"mla.latent.prepare", "mla.latent.project"}
			if n == rows {
				want = []string{"mla.latent.query.tile", "mla.latent.prepare", "mla.latent.project.tile"}
			}
			if !slices.Equal(labels, want) {
				t.Fatalf("%d rows: dispatches %v, want %v", n, labels, want)
			}
		}
		check(qb.DownloadF32(queries))
		check(ob.DownloadF32(out))
		if queries[len(queries)-1] != guard || out[len(out)-1] != guard {
			t.Fatal("projection wrote past its output")
		}
		return queries[:len(queries)-1], out[:len(out)-1]
	}
	initial := data((pos+rows+1)*stride, 37)
	tiled, scalar := buffer(initial), buffer(initial)
	gotQ, gotV := run(0, rows, tiled)
	q1, v1 := run(0, 9, scalar)
	q2, v2 := run(9, rows, scalar)
	if !slices.Equal(gotQ, append(q1, q2...)) || !slices.Equal(gotV, append(v1, v2...)) {
		t.Fatal("tiled projections differ from scalar dispatches")
	}
	got, want := make([]float32, len(initial)), make([]float32, len(initial))
	check(tiled.DownloadF32(got))
	check(scalar.DownloadF32(want))
	if !slices.Equal(got, want) {
		t.Fatal("tiled and scalar latent caches differ")
	}
	if !slices.Equal(got[:pos*stride], initial[:pos*stride]) ||
		!slices.Equal(got[(pos+rows)*stride:], initial[(pos+rows)*stride:]) {
		t.Fatal("latent cache write outside prompt rows")
	}
}

// Compare normalization directly on compressed rows against the former
// copy-and-normalize path, including the 4096-wide specialization.
func TestLatentRMSNormRows(t *testing.T) {
	if !Available() {
		t.Skip("requires Metal")
	}
	for _, tc := range []struct{ rows, dim, pad int }{{1, 512, 64}, {3, 13, 7}, {87, 512, 64}, {4, 4096, 32}} {
		t.Run(fmt.Sprintf("%dx%d", tc.rows, tc.dim), func(t *testing.T) {
			check := func(err error) {
				t.Helper()
				if err != nil {
					t.Fatal(err)
				}
			}
			buf := func(x []float32) *DeviceBuffer {
				b, err := NewDeviceBufferF32(x)
				check(err)
				t.Cleanup(b.Release)
				return b
			}
			stride, n := tc.dim+tc.pad, tc.rows*tc.dim
			src := bench.RandF32(tensor.Shape{(tc.rows-1)*stride + tc.dim}, 13).Storage().F32()
			x := buf(src)
			gain := buf(bench.RandF32(tensor.Shape{tc.dim}, 17).Storage().F32())
			const guard = -12345
			got, want := make([]float32, n+1), make([]float32, n+1)
			got[n], want[n] = guard, guard
			out, ref := buf(got), buf(want)
			r, err := NewRecorder()
			check(err)
			defer r.Free()
			if r.rmsNormRows(x, gain, out, tc.rows, tc.dim, tc.dim-1, 1e-6) == nil ||
				r.rmsNormRows(x, gain, x, tc.rows, tc.dim, stride, 1e-6) == nil ||
				r.rmsNormRows(x, gain, out, tc.rows+1, tc.dim, stride, 1e-6) == nil {
				t.Fatal("accepted invalid stride, alias or extent")
			}
			check(r.Copy2D(x, 0, stride, ref, 0, tc.dim, tc.rows, tc.dim))
			check(r.RMSNorm(ref, gain, ref, tc.rows, tc.dim, 1e-6))
			check(r.rmsNormRows(x, gain, out, tc.rows, tc.dim, stride, 1e-6))
			check(r.Finish())
			check(out.DownloadF32(got))
			check(ref.DownloadF32(want))
			if got[n] != guard || !slices.Equal(got, want) {
				t.Fatal("strided normalization differs or wrote past its output")
			}
			after := make([]float32, len(src))
			check(x.DownloadF32(after))
			if !slices.Equal(src, after) {
				t.Fatal("input or rotary suffix was modified")
			}
		})
	}
}
