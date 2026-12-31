package serve

import (
	"testing"

	"github.com/jxsl13/goai/nlp"
)

func TestSentencePieceGrammarPreservesInteriorSpace(t *testing.T) {
	vocab := []nlp.UnigramPiece{{Piece: "<unk>"}, {Piece: "▁f"}, {Piece: "o"}, {Piece: "▁o"}, {Piece: "{"}, {Piece: "\""}, {Piece: "fo"}, {Piece: "}"}}
	spm, err := nlp.NewSPM(vocab)
	if err != nil {
		t.Fatal(err)
	}
	unigram, err := nlp.NewUnigram(vocab)
	if err != nil {
		t.Fatal(err)
	}
	for _, tokenizer := range []Tokenizer{spm, unigram} {
		s := server{cfg: Config{Tokenizer: tokenizer, Vocabulary: len(vocab), EOS: []int{0}}}
		s.cfg.Generation.Grammar = "root ::= \"foo\""
		type guided interface {
			GuidedMask() []uint32
			TryAcceptGuidedToken(int) bool
		}
		// The same initial piece is valid at the start of generated text
		// whether or not a literal part of the rule was supplied by the user.
		for _, prefix := range []string{"", "f"} {
			sampler, err := s.grammarSampler(nil, prefix)
			if err != nil {
				t.Fatal(err)
			}
			g := sampler.(guided)
			first := 1
			if prefix != "" {
				first = 3
			}
			if g.GuidedMask()[0]&(1<<first) == 0 || !g.TryAcceptGuidedToken(first) {
				t.Fatalf("%T first piece %d after %q rejected", tokenizer, first, prefix)
			}
			if g.GuidedMask()[0]&(1<<3) != 0 || g.TryAcceptGuidedToken(3) || !g.TryAcceptGuidedToken(2) {
				t.Fatalf("%T grammar admitted an interior space or rejected the plain o", tokenizer)
			}
		}
		for run := 0; run < 2; run++ {
			sampler, err := s.jsonSampler(nil, schemaFor("foo"), "")
			if err != nil {
				t.Fatal(err)
			}
			g := sampler.(guided)
			for _, id := range []int{4, 5, 6} {
				if !g.TryAcceptGuidedToken(id) {
					t.Fatalf("%T schema rejected prefix ID %d", tokenizer, id)
				}
			}
			if g.GuidedMask()[0]&(1<<3) != 0 || g.TryAcceptGuidedToken(3) || !g.TryAcceptGuidedToken(2) {
				t.Fatalf("%T schema mask and shortlist must accept foo and reject fo o", tokenizer)
			}
		}
	}
}

func TestSPMCompletionContinuesPrompt(t *testing.T) {
	spm, err := nlp.NewSPM([]nlp.UnigramPiece{{Piece: "<unk>"}, {Piece: "▁Paris"}, {Piece: "▁is"}})
	if err != nil {
		t.Fatal(err)
	}
	h, requests := nativeHandler(t, "\x01\x00", func(c *Config) { c.Tokenizer = spm; c.Vocabulary = 3 })
	got := nativeReplyOf(t, h, "/completion", `{"prompt":[2],"n_predict":2}`)
	if got.Content != " Paris" || (*requests)[0].Prompt[0] != 2 {
		t.Fatalf("completion %q, prompt %v", got.Content, (*requests)[0].Prompt)
	}
}
