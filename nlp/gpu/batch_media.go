package gpu

import (
	"crypto/sha256"
	"encoding/binary"
	"fmt"
	"image"
	"math"
	"math/rand/v2"
	"slices"

	"github.com/jxsl13/goai/backend/gpudecode"
	"github.com/jxsl13/goai/tensor"
)

// PromptMedia is a projected image or audio clip inside a [BatchRequest].
type PromptMedia struct {
	// At is the index in the text prompt before which the rows are inserted.
	At int
	// Rows holds one float32 input row of the model width per position, as the
	// vision and audio projectors return them. Do not change it while the
	// request runs.
	Rows *tensor.Tensor
	// Grid is the projector's tile grid of an image for models with multi-axis
	// positions, such as Qwen3.5. Leave it zero for rows that count as
	// consecutive text positions.
	Grid image.Point
}

// mediaBatchDecoder is a batched decoder that accepts projected rows.
type mediaBatchDecoder interface {
	checkMedia(rows, width int, grid image.Point) error
	vocabulary() int
}

type mediaBatchSequence interface{ setMedia([]mediaSpan) }

// mediaSpan is a run of prompt positions with projected input rows.
type mediaSpan struct {
	start, tokens int
	rows          []float32
	grid          image.Point
}

func (s mediaSpan) end() int { return s.start + s.tokens }

// shift is the difference between the next text position and the next cache
// position that the span causes.
func (s mediaSpan) shift() int {
	if s.grid == (image.Point{}) {
		return 0
	}
	return max(s.grid.X, s.grid.Y) - s.tokens
}

// expandMedia inserts the media rows of a request into its prompt. The rows
// get token IDs beyond the vocabulary that depend on their content, so that
// prompt caches treat them like text.
func expandMedia(dec gpudecode.BatchedLlama, prompt []int, media []PromptMedia, contextSize int) ([]int, []mediaSpan, error) {
	target, ok := dec.(mediaBatchDecoder)
	if !ok {
		return nil, nil, fmt.Errorf("nlp/gpu: this batched decoder does not accept projected media rows")
	}
	total := len(prompt)
	for i, m := range media {
		if m.Rows == nil || m.Rows.Dtype() != tensor.F32 || m.Rows.Ndim() != 2 || m.Rows.Shape()[0] < 1 {
			return nil, nil, fmt.Errorf("nlp/gpu: media %d needs float32 rows", i)
		}
		if m.At < 0 || i > 0 && m.At < media[i-1].At || m.At >= len(prompt) {
			// The last prompt token gives the logits for the first reply token.
			return nil, nil, fmt.Errorf("nlp/gpu: media %d at %d is out of order or has no text behind it", i, m.At)
		}
		rows := m.Rows.Shape()[0]
		if err := target.checkMedia(rows, m.Rows.Shape()[1], m.Grid); err != nil {
			return nil, nil, err
		}
		if rows > contextSize-total {
			return nil, nil, fmt.Errorf("nlp/gpu: batch prompt with media exceeds the context of %d tokens", contextSize)
		}
		total += rows
	}
	vocab := target.vocabulary()
	for _, token := range prompt {
		if token >= vocab {
			return nil, nil, fmt.Errorf("nlp/gpu: batch prompt token %d outside the vocabulary", token)
		}
	}
	out := make([]int, 0, total)
	spans := make([]mediaSpan, len(media))
	text := 0
	for i, m := range media {
		out = append(out, prompt[text:m.At]...)
		text = m.At
		span := mediaSpan{start: len(out), tokens: m.Rows.Shape()[0], rows: projectedFloats(m.Rows), grid: m.Grid}
		ids := rand.NewChaCha8(span.digest())
		for range span.tokens {
			out = append(out, vocab+int(ids.Uint64()%uint64(math.MaxInt32-vocab)))
		}
		spans[i] = span
	}
	return append(out, prompt[text:]...), spans, nil
}

// mediaBoundary returns the last whole KV block of the next media span that
// ends after pos, or zero. A follow-up question often differs right behind the
// image, so recurrent models keep their state there.
func (r *scheduledBatchRequest) mediaBoundary(pos int) int {
	for _, span := range r.media {
		if end := span.end() - span.end()%sharedPromptBlock; end > pos {
			return end
		}
	}
	return 0
}

// digest identifies the content and the positions of the rows.
func (s mediaSpan) digest() (sum [sha256.Size]byte) {
	h := sha256.New()
	var buf [4096]byte
	head := binary.LittleEndian.AppendUint64(buf[:0], uint64(s.grid.X))
	head = binary.LittleEndian.AppendUint64(head, uint64(s.grid.Y))
	h.Write(binary.LittleEndian.AppendUint64(head, uint64(s.tokens)))
	for part := range slices.Chunk(s.rows, len(buf)/4) {
		for i, v := range part {
			binary.LittleEndian.PutUint32(buf[4*i:], math.Float32bits(v))
		}
		h.Write(buf[:4*len(part)])
	}
	h.Sum(sum[:0])
	return sum
}

// samplingHistory returns the text of the request. Samplers must not see the
// IDs of media rows, which lie outside the vocabulary.
func (r *scheduledBatchRequest) samplingHistory() []int {
	if len(r.media) == 0 {
		return r.history
	}
	if r.mediaRows == 0 {
		at := 0
		for _, span := range r.media {
			r.text = append(r.text, r.history[at:span.start]...)
			r.mediaRows += span.tokens
			at = span.end()
		}
	}
	r.text = append(r.text, r.history[len(r.text)+r.mediaRows:]...)
	return r.text
}

func (b *batchedMetalDecoder) vocabulary() int { return b.model.v }

func (b *batchedMetalDecoder) checkMedia(rows, width int, grid image.Point) error {
	d := b.model
	if d == nil {
		return fmt.Errorf("nlp/gpu: Metal batch decoder is closed")
	}
	if width != d.d {
		return fmt.Errorf("nlp/gpu: media rows have width %d, the model needs %d", width, d.d)
	}
	if d.gemma3Images || d.mla || d.embMult != 1 || d.qwen35 != nil && d.qwen35.qwen4 != nil {
		return fmt.Errorf("nlp/gpu: this architecture does not accept media rows in a batch")
	}
	if d.qwen35 == nil {
		if grid != (image.Point{}) {
			return fmt.Errorf("nlp/gpu: this architecture has no multi-axis positions")
		}
		return nil
	}
	if d.qwen35.visionSections == [4]int{} || b.paged == nil {
		return fmt.Errorf("nlp/gpu: Qwen3.5 images in a batch need multi-axis rotary metadata and shared KV")
	}
	if grid.X <= 0 || grid.Y <= 0 || grid.X > rows || grid.X*grid.Y != rows {
		return fmt.Errorf("nlp/gpu: tile grid %v does not match %d image rows", grid, rows)
	}
	return nil
}

func (s *metalBatchSequence) setMedia(spans []mediaSpan) {
	s.decoder.mu.Lock()
	defer s.decoder.mu.Unlock()
	s.media = spans
}

// mediaRow returns the input row at a cache position, or nil for text.
func (s *metalBatchSequence) mediaRow(pos, width int) []float32 {
	for _, span := range s.media {
		if pos >= span.start && pos < span.end() {
			at := (pos - span.start) * width
			return span.rows[at : at+width]
		}
	}
	return nil
}

// gatherInputs reads the embedding rows of tokens. The rows of media come from
// the sequences that states names.
func (b *batchedMetalDecoder) gatherInputs(host []float32, tokens []int, states []uint32) error {
	d := b.model
	for first := 0; first < len(tokens); {
		isText := tokens[first] < d.v
		last := first + 1
		for last < len(tokens) && (tokens[last] < d.v) == isText {
			last++
		}
		if isText {
			if err := d.gatherEmbeddings(host[first*d.d:last*d.d], tokens[first:last]); err != nil {
				return err
			}
			first = last
			continue
		}
		for i := first; i < last; i++ {
			var row []float32
			if seq := b.slotSequence(states[2*i]); seq != nil {
				row = seq.mediaRow(int(states[2*i+1]), d.d)
			}
			if row == nil {
				return fmt.Errorf("nlp/gpu: no media row for token %d", tokens[i])
			}
			copy(host[i*d.d:(i+1)*d.d], row)
		}
		first = last
	}
	return nil
}

// validInput reports whether the sequence can evaluate token at pos.
func (b *batchedMetalDecoder) validInput(seq *metalBatchSequence, token int32, pos int) bool {
	return token >= 0 && (int(token) < b.model.v || seq.mediaRow(pos, b.model.d) != nil)
}

// mediaRotary holds the angles of the rows of one batch. The rows of a step
// that the device still runs must stay unchanged while the next step is
// recorded, so the buffers take turns.
type mediaRotary struct {
	angles [2]growBuffer
	next   int
	still  growBuffer // zero frequencies: the attention kernel turns by nothing
	host   []float32
}

func (m *mediaRotary) release() {
	for i := range m.angles {
		m.angles[i].release()
	}
	m.still.release()
}

// mediaAngles returns the rotary angles of all rows if a sequence of the batch
// has multi-axis positions, and nil otherwise.
func (b *batchedMetalDecoder) mediaAngles(states []uint32) (buffer, error) {
	shifted := false
	for i := 0; i < len(states) && !shifted; i += 2 {
		if seq := b.slotSequence(states[i]); seq != nil {
			shifted = slices.ContainsFunc(seq.media, func(s mediaSpan) bool {
				return s.grid != (image.Point{}) && int(states[i+1]) >= s.start
			})
		}
	}
	if !shifted {
		return nil, nil
	}
	d, m := b.model, &b.rotary
	if m.still.b == nil {
		still, err := m.still.ensure(&d.ops, d.half)
		if err != nil {
			return nil, err
		}
		if err := still.UploadF32(make([]float32, m.still.n)); err != nil {
			return nil, err
		}
	}
	rows := len(states) / 2
	m.host = slices.Grow(m.host[:0], rows*2*d.half)[:rows*2*d.half]
	for i := range rows {
		pos := int(states[2*i+1])
		var spans []mediaSpan
		if seq := b.slotSequence(states[2*i]); seq != nil {
			spans = seq.media
		}
		grid, tile := image.Pt(1, 1), 0
		base := pos
		for _, span := range spans {
			if pos < span.start {
				break
			}
			if pos < span.end() && span.grid != (image.Point{}) {
				grid, tile = span.grid, pos-span.start
				base -= tile
				break
			}
			base += span.shift()
		}
		qwenVisionAngles(m.host[i*2*d.half:(i+1)*2*d.half], d.invHost, d.qwen35.visionSections, grid, base, tile, float64(d.posDiv))
	}
	m.next = (m.next + 1) % len(m.angles)
	angles, err := m.angles[m.next].ensure(&d.ops, len(m.host))
	if err != nil {
		return nil, err
	}
	return angles, angles.UploadF32(m.host)
}

// recordMediaRotary turns the queries and keys of all rows and returns the
// frequencies that the attention kernel must then use.
func (b *batchedMetalDecoder) recordMediaRotary(r recorder, rows int) (buffer, error) {
	d := b.model
	if b.rowAngles == nil {
		return d.dinv.b, nil
	}
	rotary, ok := r.(visionRotaryRecorder)
	if !ok {
		return nil, fmt.Errorf("nlp/gpu: Qwen3.5 images require multi-axis rotary support")
	}
	if err := rotary.VisionRotary(d.q.b, d.k.b, b.rowAngles, rows, d.h, d.kvH, d.dk, d.half); err != nil {
		return nil, err
	}
	return b.rotary.still.b, recordBarrier(r)
}
