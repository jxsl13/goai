package cpu

import (
	"fmt"
	"math"
	"runtime"
	"sync"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/internal/fmath"
	"github.com/jxsl13/goai/internal/simd"
	"github.com/jxsl13/goai/tensor"
)

// The native FP64 scan retains its established lane grouping. FP32 and
// mixed floating-point rows use independent channel bands with FP64 state.
func wkvKernelCPU(ctx *backend.Context, in []*tensor.Tensor, attrs backend.Attrs) ([]*tensor.Tensor, error) {
	if len(in) != 4 {
		return nil, fmt.Errorf("cpu: wkv wants (k,v,w,u), got %d inputs", len(in))
	}
	k, v, w, u := in[0], in[1], in[2], in[3]
	if k.Ndim() != 2 || !k.Shape().Equal(v.Shape()) {
		return nil, fmt.Errorf("cpu: wkv k/v must be equal rank-2, got %v/%v", k.Shape(), v.Shape())
	}
	seq, d := k.Shape()[0], k.Shape()[1]
	if w.Ndim() != 1 || w.Shape()[0] != d || u.Ndim() != 1 || u.Shape()[0] != d {
		return nil, fmt.Errorf("cpu: wkv w,u must be [D=%d], got %v/%v", d, w.Shape(), u.Shape())
	}
	out := tensor.NewOn(ctx.Device(), k.Dtype(), k.Shape())

	// Fast path: all inputs F64-contiguous → the channel-vectorized scan (grabs the
	// raw typed slices once; (t,c) of [seq,d] at t*d+c, channel c of [d] at c).
	kc, vc := k.Contiguous(), v.Contiguous()
	if kc.Dtype() == tensor.F64 && vc.Dtype() == tensor.F64 &&
		w.Dtype() == tensor.F64 && u.Dtype() == tensor.F64 &&
		(runtime.GOARCH != "arm64" || f32NativeKernels || seq < 8) {
		wkvParallelScanF64(kc.Storage().F64(), vc.Storage().F64(),
			w.Contiguous().Storage().F64(), u.Contiguous().Storage().F64(), out.Storage().F64(), seq, d)
		return []*tensor.Tensor{out}, nil
	}
	if vc.Dtype() == tensor.F32 || vc.Dtype() == tensor.F64 {
		if kc.Dtype() == tensor.F32 {
			wkvScan(kc.Storage().F32(), vc, w, u, out.Storage().F32(), seq, d)
		} else {
			wkvScan(kc.Storage().F64(), vc, w, u, out.Storage().F64(), seq, d)
		}
		return []*tensor.Tensor{out}, nil
	}

	// Other value dtypes retain the generic scan.
	for c := range d {
		wc, uc := w.AtF64(c), u.AtF64(c)
		aa, bb, pp := 0.0, 0.0, -1e38
		for t := range seq {
			kk, vv := k.AtF64(t, c), v.AtF64(t, c)
			ww := uc + kk
			q := fmath.Max(pp, ww)
			e1, e2 := math.Exp(pp-q), math.Exp(ww-q)
			out.SetF64((e1*aa+e2*vv)/(e1*bb+e2), t, c)
			q = fmath.Max(pp-wc, kk)
			e1, e2 = math.Exp(pp-wc-q), math.Exp(kk-q)
			aa = e1*aa + e2*vv
			bb = e1*bb + e2
			pp = q
		}
	}
	return []*tensor.Tensor{out}, nil
}

// wkvParallelScanF64 runs the channel-vectorized WKV scan across GOMAXPROCS goroutines,
// each owning a disjoint block of the d channels (channels are independent recurrences).
// Chunks are rounded up to a multiple of 4, which preserves both AVX's four-channel
// groups and Apple arm64 NEON's two-channel groups. Each channel therefore lands in
// the same group as the single-threaded scan, so the parallel scan is BIT-IDENTICAL
// to WKVScanF64 (locked by
// TestWKVScanRangeF64BitExactVsWhole). Workers write disjoint output columns → no race.
// Small work stays single-threaded (WKVScanRangeF64(0,d) ≡ WKVScanF64).
func wkvParallelScanF64(k, v, w, u, out []float64, seq, d int) {
	nw := runtime.GOMAXPROCS(0)
	//perfscan:ignore PS3011 stale line; fast path already simd WKVScanF64 vectorized
	chunk := ((d+nw-1)/nw + 3) &^ 3 // per-worker channels, rounded up to a multiple of 4
	if nw <= 1 || chunk >= d || seq*d < 1<<14 {
		simd.WKVScanRangeF64(k, v, w, u, out, seq, d, 0, d)
		return
	}
	var wg sync.WaitGroup
	for lo := 0; lo < d; lo += chunk {
		hi := lo + chunk
		if hi > d {
			hi = d
		}
		wg.Add(1)
		go func(lo, hi int) {
			defer wg.Done()
			simd.WKVScanRangeF64(k, v, w, u, out, seq, d, lo, hi)
		}(lo, hi)
	}
	wg.Wait()
}

func wkvScan[K float32 | float64](k []K, v, w, u *tensor.Tensor, out []K, seq, d int) {
	if v.Dtype() == tensor.F32 {
		wkvChannels(k, v.Storage().F32(), w, u, out, seq, d)
	} else {
		wkvChannels(k, v.Storage().F64(), w, u, out, seq, d)
	}
}

// One of the two max-shifted arguments is normally zero. Compare the
// difference itself so inf-inf continues through math.Exp as NaN.
func wkvExp(x float64) float64 {
	if x == 0 {
		return 1
	}
	return math.Exp(x)
}

func wkvChannels[K, V float32 | float64](k []K, v []V, w, u *tensor.Tensor, out []K, seq, d int) {
	parallelWork(d, 32*seq, func(lo, hi int) {
		const block = wkvBandWidth
		for base := lo; base < hi; base += block {
			n := min(hi-base, block)
			if runtime.GOARCH == "arm64" && seq >= 8 {
				if n >= 4 && wkvBatch(k, v, w, u, out, seq, d, base, n) {
					continue
				}
				// A rejected band can contain partial output. Replay
				// it from the fresh state with the original kernel.
				if w.Dtype() == tensor.F64 && u.Dtype() == tensor.F64 {
					k64, okK := any(k).([]float64)
					v64, okV := any(v).([]float64)
					if okK && okV {
						simd.WKVScanRangeF64(k64, v64, w.Contiguous().Storage().F64(), u.Contiguous().Storage().F64(), any(out).([]float64), seq, d, base, base+n)
						continue
					}
				}
			}
			var aa, bb, pp, wc, uc [block]float64
			for c := range n {
				pp[c], wc[c], uc[c] = -1e38, w.AtF64(base+c), u.AtF64(base+c)
			}
			for t := range seq {
				i := t*d + base
				for c := range n {
					j := i + c
					kk, vv := float64(k[j]), float64(v[j])
					ww := uc[c] + kk
					q := fmath.Max(pp[c], ww)
					e1, e2 := wkvExp(pp[c]-q), wkvExp(ww-q)
					out[j] = K((e1*aa[c] + e2*vv) / (e1*bb[c] + e2))
					q = fmath.Max(pp[c]-wc[c], kk)
					e1, e2 = wkvExp(pp[c]-wc[c]-q), wkvExp(kk-q)
					aa[c] = e1*aa[c] + e2*vv
					bb[c] = e1*bb[c] + e2
					pp[c] = q
				}
			}
		}
	})
}

func init() {
	std.add(backend.OpWKV, tensor.F64, wkvKernelCPU)
	std.add(backend.OpWKV, tensor.F32, wkvKernelCPU)
}

const wkvBandWidth = 16

// Batch the two nontrivial exponentials per token over a short strip
// of adjacent channels. Only the running peak is needed to form the
// arguments. The numerator and denominator advance in the second pass.
func wkvBatch[K, V float32 | float64](k []K, v []V, w, u *tensor.Tensor, out []K, seq, d, base, n int) bool {
	const block = wkvBandWidth
	var aa, bb, pp, wc, uc [block]float64
	// The initial -1e38 peak puts the first difference outside the
	// vector exponent range. Start with the ordinary scalar step.
	for c := range n {
		j := base + c
		wc[c], uc[c] = w.AtF64(j), u.AtF64(j)
		kk, vv := float64(k[j]), float64(v[j])
		ww := uc[c] + kk
		const init = -1e38
		if !(math.Abs(ww) <= math.MaxFloat64 && math.Abs(kk) <= math.MaxFloat64) {
			return false
		}
		q := max(init, ww)
		e1, e2 := wkvExp(init-q), wkvExp(ww-q)
		out[j] = K((e1*aa[c] + e2*vv) / (e1*bb[c] + e2))
		q = max(init-wc[c], kk)
		e1, e2 = wkvExp(init-wc[c]-q), wkvExp(kk-q)
		aa[c], bb[c], pp[c] = e1*aa[c]+e2*vv, e1*bb[c]+e2, q
	}
	const steps = 32
	var args, sign [steps * block * 2]float64
	for first := 1; first < seq; first += steps {
		end := min(first+steps, seq)
		off := 0
		for t := first; t < end; t++ {
			for c := range n {
				key := float64(k[t*d+base+c])
				old := pp[c] - wc[c]
				x, y := pp[c]-(uc[c]+key), old-key
				if !(math.Abs(x) <= math.MaxFloat64 && math.Abs(y) <= math.MaxFloat64) {
					return false
				}
				args[off], args[off+1] = -math.Abs(x), -math.Abs(y)
				sign[off], sign[off+1] = x, y
				pp[c] = max(old, key)
				off += 2
			}
		}
		if !simd.TryExpScaledF64Exact(args[:off], args[:off], 1) {
			return false
		}
		off = 0
		for t := first; t < end; t++ {
			for c := range n {
				j := t*d + base + c
				vv := float64(v[j])
				e1, e2 := 1.0, args[off]
				if sign[off] < 0 {
					e1, e2 = e2, 1
				}
				out[j] = K((e1*aa[c] + e2*vv) / (e1*bb[c] + e2))
				e1, e2 = 1, args[off+1]
				if sign[off+1] < 0 {
					e1, e2 = e2, 1
				}
				aa[c] = e1*aa[c] + e2*vv
				bb[c] = e1*bb[c] + e2
				off += 2
			}
		}
	}
	return true
}
