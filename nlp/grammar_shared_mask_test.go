package nlp

import "testing"

// A later sampler of one guide reuses every mask an earlier one built.
func TestGrammarSamplersShareMasks(t *testing.T) {
	grammar, err := JSONSchemaToGrammar([]byte(`{"type":"object","properties":{"name":{"type":"string"},"n":{"type":"integer"}},"required":["name","n"]}`))
	if err != nil {
		t.Fatal(err)
	}
	vocab := make([]string, 256)
	for i := range vocab {
		vocab[i] = string(rune(i))
	}
	guide, err := NewGrammarGuide(grammar, vocab)
	if err != nil {
		t.Fatal(err)
	}
	const answer = `{"n":42,"name":"x y"}`
	visit := func() (masks []*uint32) {
		g := guide.newSession()
		state := g.Start()
		for _, r := range answer {
			masks = append(masks, &g.allowedMask(state)[0])
			if state = g.Advance(state, int(r)); state < 0 {
				t.Fatalf("grammar rejects %q", r)
			}
		}
		return masks
	}
	first := visit()
	built := len(guide.masks.entries)
	if second := visit(); len(guide.masks.entries) != built || built == 0 {
		t.Fatalf("second sampler grew the masks from %d to %d", built, len(guide.masks.entries))
	} else {
		for i := range first {
			if first[i] != second[i] {
				t.Fatalf("second sampler rebuilt the mask at %q", answer[i])
			}
		}
	}
}
