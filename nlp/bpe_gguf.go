package nlp

import (
	"fmt"
	"math"
	"slices"
	"strings"
	"sync"
	"unicode/utf8"
	"unsafe"
)

// bytesToUnicode builds the reversible GPT-2 byte→Unicode map (Radford et al. 2019,
// OpenAI gpt-2 encoder.py bytes_to_unicode; §R90). Printable byte ranges (33–126,
// 161–172, 174–255) map to the same code point; every other byte b maps to 256+n for
// n = 0,1,… assigned in byte order (so space 0x20→U+0120 'Ġ', newline 0x0A→U+010A
// 'Ċ'). This lets a byte-level BPE work over ordinary printable strings while staying
// losslessly invertible. Returns the byte→rune table and the rune→byte inverse.
func bytesToUnicode() (b2u [256]rune, u2b map[rune]byte) {
	printable := func(b int) bool {
		return (b >= '!' && b <= '~') || (b >= 0xA1 && b <= 0xAC) || (b >= 0xAE && b <= 0xFF)
	}
	u2b = make(map[rune]byte, 256)
	n := 0
	for b := range 256 {
		r := rune(b)
		if !printable(b) {
			r = rune(256 + n)
			n++
		}
		b2u[b] = r
		u2b[r] = byte(b)
	}
	return b2u, u2b
}

// The byte alphabet is shared by every byte-level BPE tokenizer.
var bpeByteRunes, bpeRuneBytes = func() ([256]rune, []int16) {
	forward, inverse := bytesToUnicode()
	back := make([]int16, slices.Max(forward[:])+1)
	for i := range back {
		back[i] = -1
	}
	for r, b := range inverse {
		back[r] = int16(b)
	}
	return forward, back
}()

// BPETokenizer is a GPT-2 / HuggingFace byte-level BPE tokenizer (Sennrich et al. 2016
// BPE §R33; GPT-2 byte-level variant, Radford 2019, §R90) — the tokenizer of the
// Llama-3, Qwen, Mistral and Gemma 4 GGUF model families. The splitter defaults to
// GPT-2. Qwen4 GGUF metadata selects Qwen4's Unicode boundaries and gives a vocabulary
// entry for a complete pre-token priority over merges. Raw bytes use bytesToUnicode, and
// BPE merges are applied by RANK: the vocabulary's merge list is an ordered set of
// symbol pairs, and at each step the adjacent pair with the lowest rank (earliest in
// the list) is merged, until none remains. Because all 256 byte code points are base
// tokens, decode∘encode is byte-exact for any input (§V15).
type BPETokenizer struct {
	byteToken [256]int          // id + 1 for a one-byte piece; zero when absent
	vocab     map[string]int    // byte-mapped symbol → id
	decoder   []string          // id → byte-mapped symbol
	mergeRank map[[2]string]int // {left, right} → merge priority (list index). A struct key, not
	//                            "left right", so the O(L²) merge scan looks up a pair with ZERO
	//                            string allocation (no per-pair concat, no string() — T625 class).
	unkID        int
	hasUnk       bool
	specials     specialSet // markers parsed only by EncodeSpecial (§B60)
	lfm2         bool       // Liquid uses the Llama 3 split and whole-piece lookup
	qwen2        bool       // GGUF Qwen2/Qwen3 pre-tokenization
	qwen4        bool       // GGUF Qwen4 pre-tokenization and whole-piece vocabulary lookup
	qwen35       bool       // GGUF Qwen3.5 pre-tokenization: the Qwen4 split with ordinary merges
	inkling2     bool       // GPT-4o pre-tokenization and whole-piece vocabulary lookup
	hunyuanDense bool       // Hunyuan Dense pre-tokenization
	gemma4       bool       // raw UTF-8 with metaspace and explicit byte fallback
}

// NewBPE builds a byte-level BPE tokenizer from a vocabulary (byte-mapped token strings
// indexed by id) and an ordered merges list ("left right" per entry, lowest index =
// highest priority) — the form GGUF stores. It errors on an empty vocabulary.
func NewBPE(vocab []string, merges []string, opts ...BPEOption) (*BPETokenizer, error) {
	return newBPE(slices.Clone(vocab), len(merges), func(i int) string { return merges[i] }, opts...)
}

// newBPE owns vocab and reads each merge rule from the source list.
func newBPE(vocab []string, mergeCount int, mergeAt func(int) string, opts ...BPEOption) (*BPETokenizer, error) {
	if len(vocab) == 0 {
		return nil, fmt.Errorf("nlp: BPE needs a non-empty vocabulary")
	}
	t := &BPETokenizer{decoder: vocab}
	buildVocab := func() {
		t.vocab = make(map[string]int, len(vocab))
		for id, tok := range vocab {
			t.vocab[tok] = id
		}
		for b, symbol := range bpeByteRunes {
			if id, ok := t.vocab[string(symbol)]; ok {
				t.byteToken[b] = id + 1
			}
		}
	}
	buildRanks := func() {
		t.mergeRank = make(map[[2]string]int, mergeCount)
		// Insert earlier rules last so they win when a pair appears twice.
		for i := mergeCount - 1; i >= 0; i-- {
			l, r, ok := strings.Cut(mergeAt(i), " ")
			if ok {
				t.mergeRank[[2]string{l, r}] = i
			}
		}
	}
	// The two indexes are independent. Build large tables concurrently.
	if len(vocab) >= 1<<15 && mergeCount >= 1<<15 {
		var wg sync.WaitGroup
		wg.Go(buildVocab)
		buildRanks()
		wg.Wait()
	} else {
		buildVocab()
		buildRanks()
	}
	for _, o := range opts {
		o(t)
	}
	return t, nil
}

// BPEOption configures a BPETokenizer (functional-options idiom, §C12).
type BPEOption func(*BPETokenizer)

// WithBPEUnkID sets the id emitted when a symbol has no entry in the vocabulary.
//
// In plain terms: the "unknown token" id. This is RARE for a byte-level BPE vocabulary (GPT-2
// style), which can represent any byte and so has no true unknowns. Boundary behavior — any
// valid vocab id. SPECIAL VALUE / default: unset — unknown symbols are simply SKIPPED rather
// than mapped to an unk id (the right behavior for a complete byte-level vocab, §R90); set this
// only for a vocabulary that genuinely needs an explicit unknown token.
func WithBPEUnkID(id int) BPEOption {
	return func(t *BPETokenizer) { t.unkID, t.hasUnk = id, true }
}

// ggufPart is one token boundary during the GGUF/JSON byte-level merge: start = its
// byte offset into the immutable mapped string. A part k spans mapped[parts[k].start :
// parts[k+1].start], and rank caches the merge rank of the pair (part k, part k+1) so
// each merge recomputes only the two neighbours it touches (mirrors Tokenizer.bpePart).
// Unlike bpePart it carries no id: GGUF keeps mergeRank and vocab as SEPARATE maps
// (a merge rank is a list index, NOT a token id), so the final id is resolved by a
// vocab lookup at emit, not tracked through the merge.
type ggufPart struct{ start, rank int }

// pairRankAt returns the merge rank of the adjacent pair (part k, part k+1), or
// math.MaxInt when part k has no right neighbour or the pair is not in mergeRank. The
// two operands are SUBSTRINGS of mapped, so building the [2]string map key allocates
// nothing (the Go map lookup hashes the substrings in place) — the whole merge does
// ZERO string allocations (T625/§T938 class).
func (t *BPETokenizer) pairRankAt(mapped string, parts []ggufPart, k int) int {
	if k+2 >= len(parts) {
		return math.MaxInt
	}
	//perfscan:ignore PS3004 zero-alloc substring map lookup, small piece
	if rk, ok := t.mergeRank[[2]string{
		mapped[parts[k].start:parts[k+1].start],
		mapped[parts[k+1].start:parts[k+2].start],
	}]; ok {
		return rk
	}
	return math.MaxInt
}

// bpeInto merges one pre-token's byte-mapped string into symbols by rank, APPENDING the
// piece's token ids to out and returning the grown out plus the parts scratch for reuse on
// the next piece (caller-owned scratch, mirrors Tokenizer.bpeMergeInto, §T939). Encode
// threads one out (the whole result) and one parts scratch across every piece, so a text of
// N pieces does O(1) heap allocations for the merge instead of O(N) — the per-piece parts
// slice + the returned ids slice were the residual ~68k allocs/op after T938's byte-offset
// merge. Numerically identical to the old bpe — same merge order, same boundaries.
//
// Byte-OFFSET merge (§T938): parts are boundary offsets into the immutable mapped string,
// never per-rune substrings, and a merge DROPS a boundary rather than concatenating two
// strings. Every pair rank comes from substrings of mapped (pairRankAt), so the merge does
// ZERO string allocations. Merge order — repeatedly the LEFTMOST lowest-rank adjacent pair —
// and the final token boundaries are bit-identical to the old scan (§V15/§V16), so token ids
// are unchanged for every input. mapped is NOT retained: only map-key lookups on mapped[a:b]
// substrings, which never retain the key — so the caller may safely reuse its mapped builder.
func (t *BPETokenizer) bpeInto(mapped string, out []int, parts []ggufPart) ([]int, []ggufPart) {
	// parts[k].start = byte offset of part k; the trailing sentinel {len(mapped)}
	// makes part k span mapped[parts[k].start : parts[k+1].start]. Initial parts are
	// per-RUNE — range mapped yields each rune's leading byte offset. parts[:0] reuses the
	// caller's backing array (grows only when a piece is longer than any previously seen).
	parts = parts[:0]
	for i := range mapped {
		parts = append(parts, ggufPart{start: i, rank: math.MaxInt})
	}
	parts = append(parts, ggufPart{start: len(mapped), rank: math.MaxInt})

	// Long pieces (unbounded digit/symbol/whitespace runs from the pre-tokenizer) make the O(n²)
	// rescan+shift below quadratic; dispatch to the O(n log n) heap merge above the threshold (short
	// pieces keep the low-overhead quadratic path). Mirrors Tokenizer.bpeMergeInto (bpe.go).
	if len(parts)-1 > bpeHeapThreshold {
		return t.bpeIntoHeap(mapped, out, parts), parts
	}
	return t.bpeIntoQuad(mapped, out, parts), parts
}

// bpeIntoQuad is the O(n²) rescan+shift merge for short pieces; parts must already be seeded with the
// per-rune offsets + trailing sentinel. Split out of bpeInto so the heap path (bpeIntoHeap) can share
// the pre-tokenization and so tests can force this path regardless of length.
func (t *BPETokenizer) bpeIntoQuad(mapped string, out []int, parts []ggufPart) []int {
	// Seed every adjacent-pair rank once, tracking the leftmost lowest. A strict <
	// (first wins on ties) with minRank = MaxInt reproduces the old ascending scan
	// exactly: an unmergeable pair (rank MaxInt) is never selected.
	minRank, minI := math.MaxInt, -1
	//perfscan:ignore PS3068 seed loop over small per-word piece, optimized
	for k := 0; k < len(parts)-1; k++ {
		parts[k].rank = t.pairRankAt(mapped, parts, k)
		if parts[k].rank < minRank {
			minRank, minI = parts[k].rank, k
		}
	}
	for minRank != math.MaxInt {
		i := minI
		parts = append(parts[:i+1], parts[i+2:]...) // merge parts i,i+1: drop boundary i+1
		if i > 0 {                                  // only the two pairs touching the merge changed
			parts[i-1].rank = t.pairRankAt(mapped, parts, i-1)
		}
		parts[i].rank = t.pairRankAt(mapped, parts, i)
		minRank, minI = math.MaxInt, -1 // rescan the cached ranks for the new leftmost min
		//perfscan:ignore PS3068 rescan over small per-word piece, optimized
		for k := 0; k < len(parts)-1; k++ {
			if parts[k].rank < minRank {
				minRank, minI = parts[k].rank, k
			}
		}
	}

	for k := 0; k < len(parts)-1; k++ {
		out = t.appendPiece(out, mapped[parts[k].start:parts[k+1].start])
	}
	return out
}

// bpeIntoHeap is the O(n log n) merge for long pieces (mirrors Tokenizer.bpeMergeHeapInto): a min-heap
// of pair ranks over a doubly-linked list of rune-tokens, each merge O(log n). parts holds the immutable
// per-rune byte offsets (+ sentinel), so a merge is just splicing a node out of next[] — the surviving
// node's span [parts[i].start, parts[next[i]].start) automatically covers the absorbed tokens, and the
// id is resolved by the vocab lookup at emit. Same leftmost-lowest-rank selection ⇒ identical token ids
// (TestBPEGGUFHeapMatchesQuad). Wins on the long digit/symbol/whitespace pieces the pre-tokenizer emits.
func (t *BPETokenizer) bpeIntoHeap(mapped string, out []int, parts []ggufPart) []int {
	m := len(parts) - 1 // rune-token count; parts[m] is the {len(mapped)} sentinel
	prev := make([]int, m+1)
	next := make([]int, m+1)
	ver := make([]int, m)
	for i := 0; i <= m; i++ {
		prev[i], next[i] = i-1, i+1
	}
	pairRank := func(i int) int {
		j := next[i]
		if j >= m {
			return math.MaxInt
		}
		k := next[j] // k may be m (sentinel) → parts[k].start = len(mapped)
		if rk, ok := t.mergeRank[[2]string{mapped[parts[i].start:parts[j].start], mapped[parts[j].start:parts[k].start]}]; ok {
			return rk
		}
		return math.MaxInt
	}
	h := make([]bpeHeapItem, 0, m)
	push := func(it bpeHeapItem) {
		h = append(h, it)
		for c := len(h) - 1; c > 0; {
			p := (c - 1) / 2
			if h[p].rank < h[c].rank || (h[p].rank == h[c].rank && h[p].pos <= h[c].pos) {
				break
			}
			h[p], h[c] = h[c], h[p]
			c = p
		}
	}
	pop := func() bpeHeapItem {
		top := h[0]
		h[0] = h[len(h)-1]
		h = h[:len(h)-1]
		for c := 0; ; {
			l, r, sm := 2*c+1, 2*c+2, c
			if l < len(h) && (h[l].rank < h[sm].rank || (h[l].rank == h[sm].rank && h[l].pos < h[sm].pos)) {
				sm = l
			}
			if r < len(h) && (h[r].rank < h[sm].rank || (h[r].rank == h[sm].rank && h[r].pos < h[sm].pos)) {
				sm = r
			}
			if sm == c {
				break
			}
			h[c], h[sm] = h[sm], h[c]
			c = sm
		}
		return top
	}
	for i := 0; i < m-1; i++ {
		if r := pairRank(i); r != math.MaxInt {
			push(bpeHeapItem{r, i, 0})
		}
	}
	for len(h) > 0 {
		p := pop()
		if ver[p.pos] != p.ver {
			continue
		}
		i, j := p.pos, next[p.pos]
		if j >= m {
			continue
		}
		nj := next[j]
		next[i], prev[nj] = nj, i
		ver[i]++
		ver[j] = -1
		if pi := prev[i]; pi >= 0 {
			ver[pi]++
			if r := pairRank(pi); r != math.MaxInt {
				push(bpeHeapItem{r, pi, ver[pi]})
			}
		}
		if r := pairRank(i); r != math.MaxInt {
			push(bpeHeapItem{r, i, ver[i]})
		}
	}
	for i := 0; i != m; i = next[i] {
		out = t.appendPiece(out, mapped[parts[i].start:parts[next[i]].start])
	}
	return out
}

func (t *BPETokenizer) appendPiece(out []int, piece string) []int {
	if id, ok := t.vocab[piece]; ok && (!t.gemma4 || !t.specials.blocked(piece)) {
		return append(out, id)
	}
	if t.gemma4 {
		return t.appendGemma4Bytes(out, piece)
	}
	if t.hasUnk {
		return append(out, t.unkID)
	}
	return out
}

// Encode maps ordinary text to token IDs using the tokenizer's pre-tokenization
// rules, byte vocabulary and merge ranks. It reuses merge and mapping scratch
// across pieces. EncodeSpecial also recognizes registered marker text.
func (t *BPETokenizer) Encode(text string) []int {
	if t.gemma4 {
		return t.encodeGemma4(text)
	}
	var ids []int
	var parts []ggufPart // merge scratch, reused across pieces
	var mapped []byte    // byte→Unicode buffer, reused (truncated) across pieces
	emit := func(piece string) bool {
		// A single input byte maps to one symbol and has no merge partner.
		if len(piece) == 1 {
			if id := t.byteToken[piece[0]]; id != 0 {
				ids = append(ids, id-1)
			} else if t.hasUnk {
				ids = append(ids, t.unkID)
			}
			return true
		}
		// Printable ASCII is already in the byte vocabulary's representation.
		// Copy only spans around bytes that require a mapping.
		mapped = mapped[:0]
		start := 0
		for i := 0; i < len(piece); i++ {
			b := piece[i]
			if b < '!' || b > '~' {
				mapped = append(mapped, piece[start:i]...)
				mapped = utf8.AppendRune(mapped, bpeByteRunes[b])
				start = i + 1
			}
		}
		word := piece
		if start != 0 {
			mapped = append(mapped, piece[start:]...)
			// The merge and vocabulary lookups consume this buffer within the iteration.
			word = unsafe.String(unsafe.SliceData(mapped), len(mapped))
		}
		if t.lfm2 || t.qwen4 || t.inkling2 {
			if id, ok := t.vocab[word]; ok {
				if _, special := t.specials.byID[id]; !special {
					ids = append(ids, id)
					return true
				}
			}
		}
		ids, parts = t.bpeInto(word, ids, parts)
		return true
	}
	if t.inkling2 {
		inkling2SplitSeq(text)(emit)
	} else if t.hunyuanDense {
		hunyuanDenseSplitSeq(text)(emit)
	} else if t.lfm2 {
		splitBPEWords(text, false, 3)(emit)
	} else if t.qwen2 || t.qwen4 || t.qwen35 {
		splitBPEWords(text, !t.qwen2, 1)(emit)
	} else {
		gpt2SplitSeq(text)(emit)
	}
	return ids
}

// Decode reconstructs the original text: token ids → byte-mapped symbols → invert the
// byte→Unicode map back to raw bytes. Gemma 4 unescapes metaspace and byte pieces.
func (t *BPETokenizer) Decode(ids []int) string {
	if t.gemma4 {
		return t.decodeGemma4(ids)
	}
	if len(ids) == 1 {
		id := ids[0]
		if uint(id) >= uint(len(t.decoder)) {
			return ""
		}
		return decodeBPEBytes(t.decoder[id])
	}
	var out strings.Builder
	out.Grow(len(ids) * 4)
	var tail string
	for _, id := range ids {
		if uint(id) >= uint(len(t.decoder)) {
			continue
		}
		symbol := t.decoder[id]
		if len(tail) != 0 {
			symbol = tail + symbol
		}
		tail = writeBPEBytes(&out, symbol)
	}
	return out.String()
}

// Printable ASCII represents itself in the byte alphabet.
func decodeBPEBytes(mapped string) string {
	for i := 0; i < len(mapped); i++ {
		if b := mapped[i]; b >= '!' && b <= '~' {
			continue
		}
		var out strings.Builder
		out.Grow(len(mapped))
		out.WriteString(mapped[:i])
		writeBPEBytes(&out, mapped[i:])
		return out.String()
	}
	return mapped
}

// A caller-supplied vocabulary may split a mapped rune across token boundaries.
// Return its incomplete suffix so Decode can finish it with the next symbol.
func writeBPEBytes(out *strings.Builder, symbol string) string {
	for i, r := range symbol {
		if uint(r) < uint(len(bpeRuneBytes)) && bpeRuneBytes[r] >= 0 {
			out.WriteByte(byte(bpeRuneBytes[r]))
		} else if r == utf8.RuneError && !utf8.FullRuneInString(symbol[i:]) {
			return symbol[i:]
		}
	}
	return ""
}

// BPEFromGGUF builds a BPE tokenizer from the metadata map of a parsed GGUF
// model file (§R88): tokenizer.ggml.model must be "gpt2", "bpe", or "gemma4", with
// tokenizer.ggml.tokens (the vocabulary) and tokenizer.ggml.merges (the
// ordered "left right" merge rules). This wires a real .gguf model's embedded BPE
// tokenizer — the Llama-3 / Qwen / Mistral family — to NewBPE, so weights and tokenizer
// load from one file. SentencePiece/Unigram models ("t5"/"llama") use UnigramFromGGUF.
func BPEFromGGUF(meta map[string]any) (*BPETokenizer, error) {
	model, _ := meta[ggufTokModel].(string)
	switch model {
	case "gpt2", "bpe", "gemma4":
	case "t5", "llama":
		return nil, fmt.Errorf("nlp: GGUF tokenizer.ggml.model=%q is SentencePiece/Unigram, use UnigramFromGGUF", model)
	default:
		return nil, fmt.Errorf("nlp: GGUF tokenizer.ggml.model=%q is not a BPE tokenizer", model)
	}
	toks, ok := meta[ggufTokTokens].([]any)
	if !ok || len(toks) == 0 {
		return nil, fmt.Errorf("nlp: GGUF %s missing or empty", ggufTokTokens)
	}
	vocab := make([]string, len(toks))
	for i := range toks {
		s, ok := toks[i].(string)
		if !ok {
			return nil, fmt.Errorf("nlp: GGUF token %d is %T, want string", i, toks[i])
		}
		vocab[i] = s
	}
	// merges are required for BPE; tolerate absence as an atomic (no-merge) vocab
	merges, _ := meta["tokenizer.ggml.merges"].([]any)
	for i, m := range merges {
		if _, ok := m.(string); !ok {
			return nil, fmt.Errorf("nlp: GGUF merge %d is %T, want string", i, m)
		}
	}
	var opts []BPEOption
	if unk, ok := ggufTokenID(meta[ggufTokUnkID]); ok {
		opts = append(opts, WithBPEUnkID(unk))
	}
	t, err := newBPE(vocab, len(merges), func(i int) string { return merges[i].(string) }, opts...)
	if err != nil {
		return nil, err
	}
	// Control / user-defined / unknown tokens become the EncodeSpecial marker set (§B60).
	// Plain Encode is unaffected: it still treats every marker as literal text.
	t.lfm2 = meta["tokenizer.ggml.pre"] == "lfm2"
	t.qwen2 = meta["tokenizer.ggml.pre"] == "qwen2"
	t.qwen4 = meta["tokenizer.ggml.pre"] == "qwen4"
	t.qwen35 = meta["tokenizer.ggml.pre"] == "qwen35"
	t.inkling2 = meta["tokenizer.ggml.pre"] == "inkling2"
	t.hunyuanDense = meta["tokenizer.ggml.pre"] == "hunyuan-dense"
	t.gemma4 = model == "gemma4"
	t.AddSpecialTokens(ggufSpecials(meta, vocab))
	return t, nil
}
