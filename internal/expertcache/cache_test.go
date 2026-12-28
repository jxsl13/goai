package expertcache

import (
	"cmp"
	"fmt"
	"math/rand/v2"
	"slices"
	"testing"
)

// memory replays passes the way the executor does and checks that every
// expert is in its slot when it is used.
type memory struct {
	t      *testing.T
	slots  []int
	loaded int
}

func (m *memory) run(passes []Pass, routes []uint32) {
	m.t.Helper()
	used := map[int]bool{}
	var busy []Placement
	for i, p := range passes {
		if len(p.Hits)+len(p.Loads) == 0 {
			m.t.Fatalf("pass %d of %d is empty", i, len(passes))
		}
		for _, l := range p.Loads {
			if slices.ContainsFunc(busy, func(b Placement) bool { return b.Slot == l.Slot }) {
				m.t.Fatalf("pass %d reads into slot %d while it is in use", i, l.Slot)
			}
			m.slots[l.Slot] = l.Expert
			m.loaded++
		}
		busy = slices.Concat(p.Hits, p.Loads)
		for _, b := range busy {
			if m.slots[b.Slot] != b.Expert {
				m.t.Fatalf("pass %d finds expert %d in slot %d, want %d", i, m.slots[b.Slot], b.Slot, b.Expert)
			}
			if used[b.Expert] {
				m.t.Fatalf("expert %d runs twice", b.Expert)
			}
			used[b.Expert] = true
		}
	}
	for _, e := range slices.Compact(slices.Sorted(slices.Values(routes))) {
		if !used[int(e)] {
			m.t.Fatalf("expert %d does not run", e)
		}
		delete(used, int(e))
	}
	if len(used) != 0 {
		m.t.Fatalf("%d experts run without being selected", len(used))
	}
}

func newCache(t *testing.T, experts, slots int) (*Cache, *memory) {
	t.Helper()
	c, err := New(experts, slots)
	if err != nil {
		t.Fatal(err)
	}
	m := &memory{t: t, slots: make([]int, slots)}
	for i := range m.slots {
		m.slots[i] = absent
	}
	return c, m
}

func TestPlanPlacesEveryExpert(t *testing.T) {
	rng := rand.New(rand.NewPCG(5, 0))
	for _, size := range [][2]int{{8, 2}, {8, 3}, {16, 8}, {64, 9}, {64, 63}, {64, 64}, {256, 40}, {256, 180}} {
		c, m := newCache(t, size[0], size[1])
		split := false
		for range 300 {
			tokens := 1 + rng.IntN(1+rng.IntN(64))
			var routes []uint32
			for range tokens {
				// Low experts are popular.
				routes = append(routes, uint32(rng.IntN(1+rng.IntN(size[0]))), uint32(rng.IntN(size[0])))
			}
			passes, err := c.Plan(routes, tokens)
			if err != nil {
				t.Fatal(err)
			}
			m.run(passes, routes)
			distinct := slices.Clone(routes)
			slices.Sort(distinct)
			if n := len(slices.Compact(distinct)); (len(passes) > 1) != (n > size[1]) {
				t.Fatalf("%d experts in %d slots take %d passes", n, size[1], len(passes))
			}
			split = split || len(passes) > 1
		}
		if !split && size[0] > size[1] && size[1] < 63 {
			t.Fatalf("%v never needed several passes", size)
		}
	}
}

func TestPlanKeepsFrequentExperts(t *testing.T) {
	c, m := newCache(t, 32, 16)
	plan := func(tokens int, routes ...uint32) []Pass {
		t.Helper()
		passes, err := c.Plan(routes, tokens)
		if err != nil {
			t.Fatal(err)
		}
		m.run(passes, routes)
		return passes
	}
	// Experts 0 to 11 are used four times as often as the rest of the prompt.
	var prompt []uint32
	for e := range uint32(32) {
		for range 1 + 3*max(0, min(1, 12-int(e))) {
			prompt = append(prompt, e)
		}
	}
	for range 3 {
		plan(32, prompt...)
	}
	m.loaded = 0
	plan(1, 0, 3, 5, 7, 9, 11)
	if m.loaded != 0 {
		t.Fatalf("a long prompt evicted %d frequent experts", m.loaded)
	}
	// A new topic takes over once the old selections have decayed.
	for range 6 {
		plan(halfLife, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31)
	}
	m.loaded = 0
	plan(1, 1, 2, 3, 4)
	if m.loaded == 0 {
		t.Fatal("old experts kept every slot")
	}
	m.loaded = 0
	plan(1, 20, 25, 31)
	if m.loaded != 0 {
		t.Fatal("current experts lost their slots")
	}
}

func TestPlanAfterReset(t *testing.T) {
	c, m := newCache(t, 8, 4)
	routes := []uint32{1, 2, 3}
	for want := range 2 {
		passes, err := c.Plan(routes, 1)
		if err != nil {
			t.Fatal(err)
		}
		if m.run(passes, routes); m.loaded != 3 {
			t.Fatalf("round %d read %d experts, want 3", want, m.loaded)
		}
	}
	c.Reset()
	passes, err := c.Plan(routes, 1)
	if err != nil || len(passes) != 1 || len(passes[0].Loads) != 3 {
		t.Fatalf("after a reset: %v, %v", passes, err)
	}
	if _, err := c.Plan([]uint32{8}, 1); err == nil {
		t.Fatal("accepted an unknown expert")
	}
	for _, size := range [][2]int{{8, 1}, {8, 9}, {0, 0}} {
		if _, err := New(size[0], size[1]); err == nil {
			t.Fatalf("accepted %v", size)
		}
	}
}

// A prompt can select one expert on every row but only needs it loaded
// once. Three successive decode steps need their expert independently.
func TestPlanKeepsDecodeExpertAfterLongPrompt(t *testing.T) {
	const experts = 3
	for _, tc := range []struct {
		rows int
		keep uint32
	}{
		{2*experts - 1, 0}, // sparse batch counts all five selections
		{2 * experts, 1},   // repeats share a read from this point on
		{512, 1},
	} {
		c, m := newCache(t, experts, 2)
		run := func(routes []uint32) {
			passes, err := c.Plan(routes, len(routes))
			if err != nil {
				t.Fatal(err)
			}
			m.run(passes, routes)
		}
		run(make([]uint32, tc.rows))
		for range 3 {
			run([]uint32{1})
		}
		run([]uint32{2})
		m.loaded = 0
		run([]uint32{tc.keep})
		if m.loaded != 0 {
			t.Errorf("%d rows: evicted expert %d", tc.rows, tc.keep)
		}
	}
}

// Compare both sides of the short victim list cutoff with a full stable
// sort. Equal scores and empty slots must retain their original order.
func TestLoadStableVictims(t *testing.T) {
	rng := rand.New(rand.NewPCG(62, 95))
	for _, slots := range []int{9, 32, 178, 256} {
		for count := 1; count <= 9; count++ {
			c, _ := newCache(t, slots+count, slots)
			free := rng.Perm(slots)
			scores := make([]float64, slots)
			for i := range slots {
				if rng.IntN(10) == 0 {
					scores[i] = -1
					continue
				}
				scores[i] = float64(rng.IntN(7))
				c.expertAt[i], c.slotOf[i], c.score[i] = i, i, scores[i]
			}
			want := slices.Clone(free)
			slices.SortStableFunc(want, func(a, b int) int { return cmp.Compare(scores[a], scores[b]) })
			missing := make([]int, count)
			for i := range missing {
				missing[i] = slots + i
			}
			for i, p := range c.load(missing, free) {
				if p.Slot != want[i] || p.Expert != missing[i] {
					t.Fatalf("%d slots, %d loads: placement %d = %+v, want slot %d", slots, count, i, p, want[i])
				}
			}
		}
	}
}

func BenchmarkPlanDecode(b *testing.B) {
	const experts, slots, topK = 256, 178, 8
	for _, workingSet := range []int{128, 192, 256} {
		b.Run(fmt.Sprintf("experts=%d", workingSet), func(b *testing.B) {
			c, err := New(experts, slots)
			if err != nil {
				b.Fatal(err)
			}
			rng := rand.New(rand.NewPCG(7, 29))
			routes := make([][topK]uint32, 1024)
			for i := range routes {
				for j, e := range rng.Perm(workingSet)[:topK] {
					routes[i][j] = uint32(e)
				}
				if _, err := c.Plan(routes[i][:], 1); err != nil {
					b.Fatal(err)
				}
			}
			b.ReportAllocs()
			i := 0
			for b.Loop() {
				if _, err := c.Plan(routes[i][:], 1); err != nil {
					b.Fatal(err)
				}
				i = (i + 1) % len(routes)
			}
		})
	}
}
