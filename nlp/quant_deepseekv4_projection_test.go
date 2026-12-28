package nlp

import (
	"errors"
	"fmt"
	"math"
	"slices"
	"testing"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/nn"
	"github.com/jxsl13/goai/tensor"
)

type v4ProjectionMapper struct {
	backend.Backend
	mapped []*v4ProjectionProbe
	failAt int
	err    error
	calls  int
	groups int
}
type v4ProjectionProbe struct{ in, out, used, closed, minRows, rows int }

func (p *v4ProjectionProbe) QMatMul(x *tensor.Tensor) (*tensor.Tensor, error) {
	if x.Shape()[1] != p.in || x.Shape()[0] != p.rows || p.closed != 0 {
		return nil, fmt.Errorf("unexpected projection %v", x.Shape())
	}
	p.used++
	return tensor.New(tensor.F32, tensor.Shape{x.Shape()[0], p.out}), nil
}
func (p *v4ProjectionProbe) Close() error { p.closed++; return nil }
func (d *v4ProjectionMapper) MapGroupedQ8(raw *gguf.RawFileHandle, name string, groups int) (backend.ResidentWeight, error) {
	call := d.calls
	d.calls++
	suffix := []string{"attn_q_a", "attn_q_b", "attn_kv", "attn_output_a", "attn_output_b"}[call%5]
	if name != fmt.Sprintf("blk.%d.%s.weight", call/5, suffix) || groups != []int{1, 1, 1, d.groups, 1}[call%5] {
		return nil, fmt.Errorf("unexpected mapping %s groups %d", name, groups)
	}
	if call == d.failAt {
		return nil, d.err
	}
	shape := raw.Tensors[name].Shape
	p := &v4ProjectionProbe{in: shape[1] * groups, out: shape[0], minRows: 16}
	if suffix == "attn_q_a" || suffix == "attn_kv" {
		p.minRows = 33
	}
	d.mapped = append(d.mapped, p)
	return p, nil
}

type v4Q5Mapper struct {
	*v4ProjectionMapper
	queries int
}

func (d *v4Q5Mapper) MapGroupedQ5K(raw *gguf.RawFileHandle, name string, groups int) (backend.ResidentWeight, error) {
	if name != fmt.Sprintf("blk.%d.attn_q_a.weight", d.queries) || groups != 1 {
		return nil, fmt.Errorf("unexpected Q5_K mapping %s groups %d", name, groups)
	}
	d.queries++
	return d.v4ProjectionMapper.MapGroupedQ8(raw, name, groups)
}

func TestDeepSeekV4MapQueryQ5K(t *testing.T) {
	m := loadDeepSeekV4Fixture(t, true)
	// The probe checks dispatch only and never reads the fixture weights.
	for _, layer := range m.Layers {
		layer.Attn.QA.QT = gguf.Q5_K
	}
	dev := &v4Q5Mapper{v4ProjectionMapper: &v4ProjectionMapper{failAt: -1, groups: m.Config.OutputGroups}}
	if n, err := m.MapAttention(dev); err != nil || n != 5*len(m.Layers) || dev.queries != len(m.Layers) {
		t.Fatalf("mapped %d, Q5_K calls %d: %v", n, dev.queries, err)
	}
}

func TestDeepSeekV4MapAttention(t *testing.T) {
	m, err := QuantDeepSeekV4FromGGUF(readDeepSeekV4Fixture(t, true))
	if err != nil {
		t.Fatal(err)
	}
	fault := errors.New("map failure")
	broken := &v4ProjectionMapper{failAt: 5, err: fault, groups: m.Config.OutputGroups}
	if _, err = m.MapAttention(broken); !errors.Is(err, fault) {
		t.Fatalf("mapping error: %v", err)
	}
	for _, p := range broken.mapped {
		if p.closed != 1 {
			t.Fatal("leaked partial projection")
		}
	}
	dev := &v4ProjectionMapper{failAt: 1, err: backend.ErrQuantUnsupported, groups: m.Config.OutputGroups}
	if n, err := m.MapAttention(dev); err != nil || n != 5*len(m.Layers)-1 {
		t.Fatalf("mapped %d: %v", n, err)
	}
	if _, err = m.MapAttention(dev); err == nil {
		t.Fatal("replaced active mapping")
	}
	last := m.projections[len(m.projections)-1]
	for _, tc := range []struct {
		rows   int
		logits bool
	}{{15, true}, {16, true}, {32, true}, {33, true}, {33, false}} {
		rows := tc.rows
		for _, p := range dev.mapped {
			p.rows = rows
			if rows < p.minRows {
				p.rows = 0
			} else if p == last.qa || p == last.qb || p == last.oa || p == last.ob {
				p.rows = 0
				if tc.logits {
					p.rows = 1
				}
			}
		}
		if _, err = m.decodeRows(NewQuantProjectionContext(m.Out), m.NewDecodeState(), deepSeekV4TestPrompt(rows), tc.logits); err != nil {
			t.Fatal(err)
		}
		for i, p := range dev.mapped {
			want := 0
			if p.rows > 0 {
				want = 1
			}
			if p.used != want {
				t.Fatalf("projection %d used %d times at %d rows, want %d", i, p.used, rows, want)
			}
			p.used = 0
		}
	}
	if err = m.Close(); err != nil {
		t.Fatal(err)
	}
	for i, p := range dev.mapped {
		if p.closed != 1 {
			t.Fatalf("projection %d closed %d times", i, p.closed)
		}
	}
}

// The CPU stream mix feeds both attention and the expert router. Batching
// it must retain the single-row reduction order, including for a short tail.
func TestDeepSeekV4StreamWeightsBatch(t *testing.T) {
	dev, ok := backend.Get(backend.CPUQ8K)
	if !ok {
		t.Skip("requires CPUQ8K")
	}
	ctx := backend.NewContext().WithBackend(dev)
	m := loadDeepSeekV4Fixture(t, false)
	mix := m.Layers[0].AttnMix
	width := m.Config.Streams * m.Config.Dim
	x := make([]float32, 32*width)
	for i := range x {
		x[i] = float32(math.Sin(.013 * float64(i)))
	}
	var want []float32
	for i := range 32 {
		row, err := m.streamWeights(ctx, mix, x[i*width:][:width])
		if err != nil {
			t.Fatal(err)
		}
		want = append(want, row...)
	}
	for _, n := range []int{2, 7, 8, 17, 32} {
		got, err := m.streamWeights(ctx, mix, x[:n*width])
		if err != nil {
			t.Fatal(err)
		}
		if !slices.Equal(got, want[:n*mix.Weights.Out]) {
			t.Fatalf("stream mixing changed with %d rows", n)
		}
	}
}

type v4PromptBank struct {
	v4TestBank
	rows int
}

func (b *v4PromptBank) ExpertPromptRows() int { return b.rows }

func TestDeepSeekV4PromptRows(t *testing.T) {
	dev, ok := backend.Get(backend.CPUQ8K)
	if !ok {
		t.Skip("requires CPUQ8K")
	}
	ctx := backend.NewContext().WithBackend(dev)
	m := loadDeepSeekV4Fixture(t, true)
	check := func(want int) {
		t.Helper()
		if got := m.promptRows(ctx); got != want {
			t.Fatalf("prompt rows = %d, want %d", got, want)
		}
	}
	check(32)
	m.banks = make([]backend.RoutedIQExperts, len(m.Layers))
	for i := range m.banks {
		m.banks[i] = &v4PromptBank{rows: 256}
	}
	check(32)
	m.attention = new(v4AttentionProbe)
	check(256)
	if got := m.promptRows(ctx.WithBackend(backend.Reference())); got != 32 {
		t.Fatalf("reference rows = %d", got)
	}
	m.banks[1] = &v4PromptBank{rows: 0}
	check(32)
	m.banks[1] = nil
	check(32)
}

func TestDeepSeekV4HostProjectionChunks(t *testing.T) {
	dev, ok := backend.Get(backend.CPUQ8K)
	if !ok {
		t.Skip("requires CPUQ8K")
	}
	ctx := backend.NewContext().WithBackend(dev)
	m := loadDeepSeekV4Fixture(t, true)
	w := m.Layers[0].Attn.QA
	x := tensor.New(tensor.F32, tensor.Shape{259, w.In})
	for i := range x.Storage().F32() {
		x.Storage().F32()[i] = float32(math.Sin(.013 * float64(i)))
	}
	var want []float32
	for i := 1; i < 259; i++ {
		row, err := x.Slice(0, i, i+1)
		if err != nil {
			t.Fatal(err)
		}
		y, err := qwen35Project(ctx, nil, w, row)
		if err != nil {
			t.Fatal(err)
		}
		want = append(want, y...)
	}
	for _, n := range []int{31, 32, 33, 64, 95, 96, 129, 255, 256, 258} {
		rows, err := x.Slice(0, 1, 1+n)
		if err != nil {
			t.Fatal(err)
		}
		got, err := deepSeekV4HostProject(ctx, w, rows)
		if err != nil {
			t.Fatal(err)
		}
		if !slices.Equal(got, want[:n*w.Out]) {
			t.Fatalf("host projection changed with %d rows", n)
		}
	}
}

func deepSeekV4BF16Fixture(t testing.TB, rows, in, out int) (*backend.Context, *nn.QuantLinear, *tensor.Tensor) {
	t.Helper()
	dev, ok := backend.Get(backend.CPUQ8K)
	if !ok {
		t.Skip("requires CPUQ8K")
	}
	ctx := backend.NewContext().WithBackend(dev)
	weights := tensor.New(tensor.F32, tensor.Shape{out, in})
	for i := range weights.Storage().F32() {
		weights.Storage().F32()[i] = float32(math.Sin(float64(i) * .047))
	}
	raw, err := gguf.Quantize(weights, gguf.BF16)
	if err != nil {
		t.Fatal(err)
	}
	w := &nn.QuantLinear{Weight: raw, In: in, Out: out, QT: gguf.BF16}
	t.Cleanup(func() { _ = w.Close() })
	x := tensor.New(tensor.F32, tensor.Shape{rows + 1, in})
	for i := range x.Storage().F32() {
		x.Storage().F32()[i] = float32(math.Cos(float64(i) * .013))
	}
	return ctx, w, x
}

func TestDeepSeekV4BF16Router(t *testing.T) {
	ctx, w, x := deepSeekV4BF16Fixture(t, 256, 512, 64)
	var want []float32
	for i := 1; i <= 256; i++ {
		row, err := x.Slice(0, i, i+1)
		if err != nil {
			t.Fatal(err)
		}
		y, err := qwen35Project(ctx, nil, w, row)
		if err != nil {
			t.Fatal(err)
		}
		want = append(want, y...)
	}
	for _, n := range []int{1, 7, 8, 9, 16, 31, 32, 33, 115, 256} {
		rows, err := x.Slice(0, 1, n+1)
		if err != nil {
			t.Fatal(err)
		}
		got, err := deepSeekV4HostProject(ctx, w, rows)
		if err != nil {
			t.Fatal(err)
		}
		if !slices.Equal(got, want[:n*w.Out]) {
			t.Fatalf("BF16 router differs from the single-row reference at %d rows", n)
		}
	}
}

func BenchmarkDeepSeekV4BF16Router(b *testing.B) {
	ctx, w, x := deepSeekV4BF16Fixture(b, 256, 4096, 256)
	for _, n := range []int{8, 32, 256} {
		rows, err := x.Slice(0, 1, n+1)
		if err != nil {
			b.Fatal(err)
		}
		for _, mode := range []string{"single", "batch"} {
			b.Run(fmt.Sprintf("%d/%s", n, mode), func(b *testing.B) {
				b.ReportAllocs()
				for b.Loop() {
					var err error
					if mode == "single" {
						_, err = qwen35Project(ctx, nil, w, rows)
					} else {
						_, err = deepSeekV4HostProject(ctx, w, rows)
					}
					if err != nil {
						b.Fatal(err)
					}
				}
			})
		}
	}
}
