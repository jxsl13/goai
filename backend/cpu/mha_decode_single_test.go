package cpu

import (
	"math"
	"testing"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/tensor"
)

func TestGroupedDecodeSingleKey(t *testing.T) {
	p, _ := backend.Get(backend.CPU)
	ctx := backend.NewContext().WithBackend(p)
	for _, shape := range [][4]int{{1, 1, 32, 1}, {6, 2, 80, 19}, {32, 4, 64, 1}, {4, 4, 128, 37}} {
		h, kv, dk, keys := shape[0], shape[1], shape[2], shape[3]
		g := mhaGeo{sq: 1, sk: keys, dm: h * dk, kvDM: kv * dk, dk: dk, heads: h, rep: h / kv, off: keys - 1, window: 1, scale: 1 / math.Sqrt(float64(dk)), slopes: backend.ALiBiSlopes(h)}
		ins := []*tensor.Tensor{tensor.New(tensor.F32, tensor.Shape{1, g.dm}), tensor.New(tensor.F32, tensor.Shape{keys, g.kvDM}), tensor.New(tensor.F32, tensor.Shape{keys, g.kvDM})}
		q, k, v := ins[0].Storage().F32(), ins[1].Storage().F32(), ins[2].Storage().F32()
		start := (keys - 1) * g.kvDM
		if start > 0 {
			k[0], v[0] = float32(math.NaN()), float32(math.Inf(1))
		}
		for i := range v[start:] {
			v[start+i] = float32(i+1) / 7
		}
		for _, tc := range []struct {
			input, index int
			bits         uint32
			direct       bool
		}{
			{0, 0, 0x7f7fffff, true}, {1, start, 0xff7fffff, true}, {2, start, 1, true},
			{0, 0, 0x7fc02345, false}, {1, start, 0x7f800000, false}, {2, start, 0xff800000, false}, {2, start, 0x80000000, false}, {2, start, 0x7fc01234, false},
		} {
			data := ins[tc.input].Storage().F32()
			old := data[tc.index]
			data[tc.index] = math.Float32frombits(tc.bits)
			want, dst := make([]float32, g.dm), make([]float32, g.dm)
			mhaFwd(q, k, v, want, g)
			direct := singleKeyDecodeF32(q, k, v, dst, g)
			if direct != tc.direct {
				t.Fatalf("shape %v value %08x direct=%t", shape, tc.bits, direct)
			}
			got, err := backend.Execute(ctx, backend.OpMHA, ins, backend.AttnAttrs{Heads: h, KVHeads: kv, Window: 1, ALiBi: true})
			if err != nil {
				t.Fatal(err)
			}
			for i, x := range want {
				if math.Float32bits(got[0].Storage().F32()[i]) != math.Float32bits(x) || (direct && math.Float32bits(dst[i]) != math.Float32bits(x)) {
					t.Fatalf("shape %v input %d value %08x output %d differs", shape, tc.input, tc.bits, i)
				}
			}
			data[tc.index] = old
		}
		for _, scale := range []float64{math.Inf(1), math.NaN(), math.MaxFloat64} {
			g.scale = scale
			if singleKeyDecodeF32(q, k, v, make([]float32, g.dm), g) {
				t.Fatal("accepted unbounded scale")
			}
		}
	}
}
