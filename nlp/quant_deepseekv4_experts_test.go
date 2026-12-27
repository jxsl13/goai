package nlp

import (
	"errors"
	"fmt"
	"testing"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/format/gguf"
)

type v4TestMapper struct {
	backend.Backend
	banks  []*v4TestBank
	failAt int
	err    error
	calls  int
}

func (d *v4TestMapper) MapIQExperts(raw *gguf.RawFileHandle, names [3]string) (backend.RoutedIQExperts, error) {
	layer := d.calls
	d.calls++
	for i, name := range names {
		if name != fmt.Sprintf("blk.%d.%s", layer, expertWeightNames[i]) || len(raw.Tensors[name].Shape) != 3 {
			return nil, fmt.Errorf("unexpected bank %s", name)
		}
	}
	if layer == d.failAt {
		return nil, d.err
	}
	bank := new(v4TestBank)
	d.banks = append(d.banks, bank)
	return bank, nil
}

type v4TestBank struct{ adds, closes int }

func (b *v4TestBank) Add(dst, x []float32, routes [][]backend.ExpertToken, limit float32) error {
	if b.closes != 0 || len(dst) != len(x) || len(x) == 0 || len(routes) == 0 {
		return fmt.Errorf("invalid expert call")
	}
	b.adds++
	return nil
}
func (b *v4TestBank) Close() error { b.closes++; return nil }

func TestDeepSeekV4ExpertMapping(t *testing.T) {
	raw := readDeepSeekV4Fixture(t, true)
	m, err := QuantDeepSeekV4FromGGUF(raw)
	if err != nil {
		t.Fatal(err)
	}
	fault := errors.New("mapping failed")
	broken := &v4TestMapper{failAt: 2, err: fault}
	if n, err := m.MapExperts(broken); n != 0 || !errors.Is(err, fault) {
		t.Fatalf("partial mapping = %d, %v", n, err)
	}
	for _, bank := range broken.banks {
		if bank.closes != 1 {
			t.Fatal("partial mapping retained")
		}
	}
	// One unsupported layer keeps its CPU experts. All other layers map
	// once and serve both prompt and decode before the model closes.
	dev := &v4TestMapper{failAt: 1, err: backend.ErrQuantUnsupported}
	if n, err := m.MapExperts(dev); n != len(m.Layers)-1 || err != nil {
		t.Fatalf("mapped %d layers: %v", n, err)
	}
	if _, err := m.MapExperts(dev); err == nil {
		t.Fatal("replaced active mapping")
	}
	if _, err := m.Generate([]int{1, 2, 3}, 2, Greedy()); err != nil {
		t.Fatal(err)
	}
	if err := m.Close(); err != nil {
		t.Fatal(err)
	}
	for i, bank := range dev.banks {
		if bank.adds != 2 || bank.closes != 1 {
			t.Fatalf("bank %d calls %d, closes %d", i, bank.adds, bank.closes)
		}
	}
}

type v4ConcurrentBank struct {
	v4TestBank
	sharedCalls int
}

func (b *v4ConcurrentBank) AddWithShared(x []float32, routes [][]backend.ExpertToken, limit float32, shared func() ([]float32, error)) ([]float32, error) {
	b.sharedCalls++
	out, err := shared()
	if err != nil {
		return nil, err
	}
	return out, b.Add(out, x, routes, limit)
}

func TestDeepSeekV4SharedExpertDispatch(t *testing.T) {
	cpu, ok := backend.Get(backend.CPUQ8K)
	if !ok {
		t.Skip("requires CPUQ8K")
	}
	m := loadDeepSeekV4Fixture(t, true)
	bank := new(v4ConcurrentBank)
	m.banks = make([]backend.RoutedIQExperts, len(m.Layers))
	m.banks[0] = bank
	st := m.NewDecodeState()
	ctx := backend.NewContext().WithBackend(cpu)
	if _, err := m.decodeRows(ctx, st, deepSeekV4TestPrompt(8), true); err != nil {
		t.Fatal(err)
	}
	if _, err := m.DecodeStep(ctx, st, 2); err != nil {
		t.Fatal(err)
	}
	if bank.sharedCalls != 2 || bank.adds != 2 {
		t.Fatalf("shared calls=%d, total=%d", bank.sharedCalls, bank.adds)
	}
	// Other contexts still use the synchronous capability.
	if _, err := m.DecodeStep(ctx.WithBackend(backend.Reference()), st, 3); err != nil {
		t.Fatal(err)
	}
	if bank.sharedCalls != 2 || bank.adds != 3 {
		t.Fatalf("fallback shared calls=%d, total=%d", bank.sharedCalls, bank.adds)
	}
}
