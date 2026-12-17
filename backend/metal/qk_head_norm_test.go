//go:build darwin && cgo

package metal

import (
	"math"
	"slices"
	"testing"
)

func TestQKHeadNormMatchesSeparateRMSNorm(t *testing.T) {
	if !Available() {
		t.Skip("requires Metal")
	}
	for _, dim := range []int{128, 256} {
		checkQKHeadNorm(t, dim)
	}
}

func checkQKHeadNorm(t *testing.T, dim int) {
	t.Helper()
	const seq, headsQ, headsK = 3, 4, 2
	qWidth, kWidth := headsQ*dim, headsK*dim
	const qEps, kEps = 1e-5, 1e-6
	qValues, kValues := make([]float32, seq*qWidth), make([]float32, seq*kWidth)
	for i := range qValues {
		qValues[i] = float32(math.Sin(float64(i) * 0.073))
	}
	for i := range kValues {
		kValues[i] = float32(math.Cos(float64(i) * 0.119))
	}
	qGain, kGain := make([]float32, dim), make([]float32, dim)
	for i := range qGain {
		qGain[i], kGain[i] = 0.6+float32(i)/200, 1.1-float32(i)/300
	}
	push := func(values []float32) *DeviceBuffer {
		t.Helper()
		buffer, err := NewDeviceBufferF32(values)
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(buffer.Release)
		return buffer
	}
	read := func(buffer *DeviceBuffer, n int) []float32 {
		t.Helper()
		values := make([]float32, n)
		if err := buffer.DownloadF32(values); err != nil {
			t.Fatal(err)
		}
		return values
	}
	must := func(err error) {
		t.Helper()
		if err != nil {
			t.Fatal(err)
		}
	}
	qRef, kRef, qg, kg := push(qValues), push(kValues), push(qGain), push(kGain)
	q, k := push(qValues), push(kValues)
	stride := qWidth + 2*kWidth
	packed := make([]float32, seq*stride)
	for row := range seq {
		copy(packed[row*stride:], qValues[row*qWidth:(row+1)*qWidth])
		copy(packed[row*stride+qWidth:], kValues[row*kWidth:(row+1)*kWidth])
		for i := row*stride + qWidth + kWidth; i < (row+1)*stride; i++ {
			packed[i] = float32(i) * 0.001
		}
	}
	qkv := push(packed)
	// Qwen3.5 interleaves each query with a gate that the output projection needs later.
	gated := make([]float32, 2*len(qValues))
	for head := range seq * headsQ {
		copy(gated[2*head*dim:], qValues[head*dim:(head+1)*dim])
		for j := range dim {
			gated[(2*head+1)*dim+j] = float32(head*dim + j + 1)
		}
	}
	src, dst, keys := push(gated), push(make([]float32, len(qValues))), push(kValues)
	r, err := NewRecorder()
	must(err)
	defer r.Free()
	must(r.RMSNorm(qRef, qg, qRef, seq*headsQ, dim, qEps))
	must(r.RMSNorm(kRef, kg, kRef, seq*headsK, dim, kEps))
	must(r.QKHeadNorm(q, k, qg, kg, seq, qWidth, kWidth, 0, headsQ, headsK, dim, qEps, kEps))
	must(r.QKHeadNorm(qkv, qkv, qg, kg, seq, stride, stride, qWidth, headsQ, headsK, dim, qEps, kEps))
	rec := decodeRecorder{r}
	for _, invalid := range []*DeviceBuffer{dst, keys, qg} {
		if err := rec.GatedQKHeadNorm(invalid, dst, keys, qg, kg, seq, headsQ, headsK, dim, qEps, kEps); err == nil {
			t.Fatal("accepted overlapping or undersized gated query input")
		}
	}
	must(rec.GatedQKHeadNorm(src, dst, keys, qg, kg, seq, headsQ, headsK, dim, qEps, kEps))
	must(r.Finish())
	wantQ, wantK := read(qRef, len(qValues)), read(kRef, len(kValues))
	if !slices.Equal(read(dst, len(qValues)), wantQ) || !slices.Equal(read(keys, len(kValues)), wantK) || !slices.Equal(read(src, len(gated)), gated) {
		t.Fatalf("head width %d: gated normalization differs from RMSNorm or modified its input", dim)
	}
	if !slices.Equal(read(q, len(qValues)), wantQ) || !slices.Equal(read(k, len(kValues)), wantK) {
		t.Fatal("combined normalization of separate Q/K differs from RMSNorm")
	}
	for row := range seq {
		copy(packed[row*stride:], wantQ[row*qWidth:(row+1)*qWidth])
		copy(packed[row*stride+qWidth:], wantK[row*kWidth:(row+1)*kWidth])
	}
	if !slices.Equal(read(qkv, len(packed)), packed) {
		t.Fatal("combined normalization of packed QKV differs from RMSNorm or changed V")
	}
}
