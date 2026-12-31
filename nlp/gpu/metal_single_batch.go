package gpu

import (
	"fmt"
	"slices"

	"github.com/jxsl13/goai/backend/gpudecode"
	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/internal/generation"
	"github.com/jxsl13/goai/internal/ggufdispatch"
	"github.com/jxsl13/goai/internal/sampling"
	"github.com/jxsl13/goai/tensor"
)

// NewSingleMetalBatchDecoder adapts a mapped Metal decoder to a scheduler
// with one sequence slot. Optional settings apply to Qwen3.5 checkpoints.
// Keep raw open until Close.
func NewSingleMetalBatchDecoder(raw *gguf.RawFileHandle, contextLimit int, options ...Qwen35MetalOption) (gpudecode.BatchedLlama, error) {
	var dec *Decoder
	var err error
	if len(options) == 0 {
		dec, err = NewMetalFromGGUF(raw, contextLimit)
	} else {
		if raw == nil || raw.RawFile == nil {
			return nil, fmt.Errorf("nlp/gpu: missing Metal batch GGUF")
		}
		arch, _ := raw.Metadata["general.architecture"].(string)
		if arch != "qwen35" && arch != "qwen35moe" {
			return nil, fmt.Errorf("nlp/gpu: Qwen3.5 Metal options require a Qwen3.5 checkpoint")
		}
		dec, err = NewQuantQwen35MetalFromGGUF(raw, contextLimit, options...)
	}
	if err != nil {
		return nil, err
	}
	family := ggufdispatch.Family(raw)
	reusable := dec.eager != nil || MetalSupportsBatching(family)
	return &singleDecoder{dec: dec, reusable: reusable, hybrid: dec.qwen35 != nil || dec.nemotronH != nil}, nil
}

// Adapt a single-sequence decoder to the scheduler's admission queue.
type singleDecoder struct {
	dec              *Decoder
	seq              *singleSequence
	reusable, hybrid bool
	live, prompt     []int
	checkpoint       *Qwen35Checkpoint
	mixerState       buffer
	branch           []int
	branchState      buffer
	periodic         []nemotronCheckpoint
}

type singleSequence struct {
	owner          *singleDecoder
	pos            int
	residentFinal  bool // scheduler will sample the last resident logit row before advancing
	verify         greedyVerifier
	rollback       speculativeRollback
	skipCheckpoint bool
	branch         []int // requested snapshot prefix, borrowed during prefill
	cacheBytes     int64
	interval       int
	periodicLimit  int
}

func (s *singleSequence) Len() int { return s.pos }
func (s *singleSequence) Release() {
	if s.owner.seq == s {
		s.rollback.release()
		s.owner.seq = nil
		d := s.owner
		if s.cacheBytes < 0 {
			d.clearPrompt()
		} else if s.cacheBytes > 0 && len(d.prompt) > 0 && d.dec.promptSnapshotBytes() > s.cacheBytes {
			d.clearCheckpoint()
		}
	}
}

func (d *singleDecoder) withBatchResources(run func() error) error {
	if scope := d.dec.ops.withDecodeResources; scope != nil {
		return scope(run)
	}
	return run()
}

func (d *singleDecoder) Ctx() int { return d.dec.Ctx() }
func (d *singleDecoder) Close() {
	d.clearPrompt()
	d.dec.Release()
}

// SetFastCachedAttention configures a single-slot adapter before admission.
func (d *singleDecoder) SetFastCachedAttention(enabled bool) {
	d.clearPrompt()
	d.dec.SetFastCachedAttention(enabled)
}

func (d *singleDecoder) NewSequence() gpudecode.BatchSequence {
	if d.seq != nil {
		return nil
	}
	d.clearPrompt()
	d.seq = &singleSequence{owner: d}
	return d.seq
}

func (d *singleDecoder) AdvanceUncomputed(sequence gpudecode.BatchSequence, position int) error {
	if d.seq == nil || sequence != d.seq || d.seq.pos != 0 || position < 0 || position > d.Ctx() ||
		d.dec.hasUncheckpointedRecurrentState() {
		return fmt.Errorf("nlp/gpu: invalid timing-only single sequence position")
	}
	d.dec.dropPending()
	if d.dec.qwen35 != nil {
		d.dec.qwen35.nextPos = position
	}
	d.seq.pos = position
	return nil
}

func (d *singleDecoder) NewSequenceForPrompt(prompt []int) gpudecode.BatchSequence {
	return d.newPromptSequence(prompt, false)
}

func (d *singleDecoder) newPromptSequence(prompt []int, useFinalRow bool) gpudecode.BatchSequence {
	if d.seq != nil {
		return nil
	}
	if !d.reusable || len(prompt) == 0 {
		return d.NewSequence()
	}
	pos, final, restore := d.singlePrefixMatch(prompt, useFinalRow)
	if restore && d.restoreCheckpoint(pos) != nil {
		pos = 0
	}
	d.live = nil
	// Rewinding invalidates later checkpoints because the next append
	// can overwrite their attention KV.
	d.trimPeriodic(pos)
	if pos < len(d.branch) {
		d.clearBranch()
	}
	if pos < len(d.prompt) {
		d.clearCheckpoint()
	}
	d.seq = &singleSequence{owner: d, pos: pos, residentFinal: final}
	if d.dec.nemotronH != nil && len(prompt) >= nemotronBranchMin {
		cut := len(prompt) - nemotronBranchRows
		if cut > pos {
			d.seq.branch = prompt[:cut]
		}
	}
	return d.seq
}

func (d *singleDecoder) singlePrefixMatch(prompt []int, useFinalRow bool) (int, bool, bool) {
	prefix := prompt[:len(prompt)-1]
	pos := generation.SharedPrefix(prefix, d.live)
	// All rows of an exact match, including its final logits, are still resident.
	// Only the scheduler can consume this row before submitting the next token.
	final := useFinalRow && d.dec.eager != nil && d.dec.logits.b != nil &&
		pos == len(prefix) && len(d.live) == len(prompt) && d.live[pos] == prompt[pos]
	if final {
		pos++
	}
	// Recurrent state and sliding windows can continue from their live
	// position. A shorter match would require restoring earlier state.
	if pos < len(d.live) && (d.hybrid || d.dec.eager != nil) {
		pos = 0
	}
	restore := d.hybrid && len(d.prompt) > pos && len(prefix) >= len(d.prompt) && slices.Equal(prefix[:len(d.prompt)], d.prompt)
	if restore {
		pos = len(d.prompt)
	}
	if len(d.branch) > pos && len(prefix) >= len(d.branch) && slices.Equal(prefix[:len(d.branch)], d.branch) {
		pos, restore = len(d.branch), true
	}
	for i := len(d.periodic) - 1; i >= 0; i-- {
		p := d.periodic[i].prefix
		if len(p) <= pos {
			break
		}
		if len(prefix) >= len(p) && slices.Equal(prefix[:len(p)], p) {
			return len(p), false, true
		}
	}
	return pos, final, restore
}

func (d *singleDecoder) clearPrompt() {
	d.live = nil
	d.trimPeriodic(0)
	d.clearBranch()
	d.clearCheckpoint()
}

func (d *singleDecoder) clearBranch() {
	if d.branchState != nil {
		d.branchState.Release()
	}
	d.branch, d.branchState = nil, nil
}

func (d *singleDecoder) restoreCheckpoint(pos int) error {
	for _, p := range d.periodic {
		if len(p.prefix) == pos {
			return d.dec.nemotronH.copyPromptState(p.state, pos, true)
		}
	}
	if pos == len(d.branch) && d.branchState != nil {
		return d.dec.nemotronH.copyPromptState(d.branchState, pos, true)
	}
	if m := d.dec.nemotronH; m != nil {
		return m.copyPromptState(d.mixerState, len(d.prompt), true)
	}
	return d.dec.RestoreQwen35(d.checkpoint)
}

func (d *singleDecoder) clearCheckpoint() {
	if d.mixerState != nil {
		d.mixerState.Release()
		d.mixerState = nil
	}
	d.checkpoint.Release()
	d.checkpoint, d.prompt = nil, nil
}

func (s *singleSequence) setPromptLimits(cfg *BatchSchedulerConfig) {
	limit, cacheBytes := cfg.MaxCheckpoints, cfg.PromptCacheBytes
	s.skipCheckpoint = limit < 0 || cacheBytes > 0 && s.owner.dec.promptSnapshotBytes() > cacheBytes
	s.cacheBytes = cacheBytes
	if s.skipCheckpoint || limit == 1 || cacheBytes > 0 && s.owner.dec.promptSnapshotBytes() > cacheBytes/2 {
		s.branch = nil
	}
	if len(s.branch) > 0 {
		s.interval = max(nemotronChunkRows, cfg.CheckpointInterval)
		s.periodicLimit = nemotronPeriodicLimit
		if limit > 0 {
			s.periodicLimit = min(s.periodicLimit, limit-2)
		}
		if size := s.owner.dec.promptSnapshotBytes(); cacheBytes > 0 && size > 0 {
			s.periodicLimit = min(s.periodicLimit, int(cacheBytes/size)-2)
		}
	}
}

func (s *singleSequence) RememberPrompt(tokens []int) {
	d := s.owner
	if s.skipCheckpoint || d.seq != s || !d.hybrid || len(tokens) == 0 || len(tokens) != s.pos || slices.Equal(d.prompt, tokens) {
		return
	}
	d.clearCheckpoint()
	if m := d.dec.nemotronH; m != nil {
		if m.snapshotBytes == 0 {
			return
		}
		data, err := d.dec.ops.scratchBuffer(int(m.snapshotBytes / 4))
		if err != nil {
			return
		}
		if err := m.copyPromptState(data, s.pos, false); err != nil {
			data.Release()
			return
		}
		d.mixerState, d.prompt = data, slices.Clone(tokens)
		return
	}
	if checkpoint, err := d.dec.CheckpointQwen35(); err == nil {
		d.checkpoint, d.prompt = checkpoint, slices.Clone(tokens)
	}
}

func (s *singleSequence) RememberConsumed(tokens []int) {
	d := s.owner
	if d.seq == s && d.reusable && len(tokens) == s.pos {
		d.live = slices.Clone(tokens)
	}
}

func (d *singleDecoder) step(active []gpudecode.BatchSequence, tokens []int32) ([]float32, error) {
	if len(active) != 1 || len(tokens) != 1 || d.seq == nil || active[0] != d.seq {
		return nil, fmt.Errorf("nlp/gpu: invalid single-decoder step")
	}
	out, err := d.dec.Step(int(tokens[0]), d.seq.pos)
	if err != nil {
		return nil, err
	}
	d.seq.pos++
	return out, nil
}

func (d *singleDecoder) Decode(active []gpudecode.BatchSequence, tokens []int32) ([]int32, error) {
	if len(active) == 1 && len(tokens) == 1 && d.seq != nil && active[0] == d.seq && !deviceTopKSamplingDisabled() {
		id, used, err := d.dec.stepGreedyToken(int(tokens[0]), d.seq.pos)
		if err != nil {
			return nil, err
		}
		if used {
			d.seq.pos++
			return []int32{int32(id)}, nil
		}
	}
	row, err := d.step(active, tokens)
	if err != nil {
		return nil, err
	}
	return []int32{int32(sampling.Argmax(row))}, nil
}

func (d *singleDecoder) supportsLookup() bool { return !d.dec.hasUncheckpointedRecurrentState() }

func (d *singleDecoder) verifyLookup(seq gpudecode.BatchSequence, window []int) ([]int, error) {
	s := d.seq
	if s == nil || seq != s {
		return nil, fmt.Errorf("nlp/gpu: invalid single-decoder speculative step")
	}
	if s.verify.target == nil {
		s.verify = newGreedyVerifier(d.dec)
		rollback, err := newSpeculativeRollback(d.dec)
		if err != nil {
			return nil, err
		}
		s.rollback = rollback
	}
	if err := s.rollback.save(s.pos, len(window)); err != nil {
		return nil, err
	}
	verified, err := s.verify.verify(window, s.pos)
	if err != nil {
		return nil, err
	}
	if err := s.rollback.accept(window, s.pos, len(window), len(verified)); err != nil {
		return nil, err
	}
	s.pos += len(verified)
	return verified, nil
}

func (d *singleDecoder) Logits(active []gpudecode.BatchSequence, tokens []int32) (gpudecode.BatchLogits, error) {
	row, err := d.step(active, tokens)
	if err != nil {
		return nil, err
	}
	return singleLogits{row: row}, nil
}

func (d *singleDecoder) Prefill(active []gpudecode.BatchSequence, prompts [][]int32) ([]int32, error) {
	return d.prefill(active, prompts, false)
}

// The scheduler samples the last token separately. Earlier prompt rows
// need KV, but their final projection and vocabulary readback are unused.
func (d *singleDecoder) prefillBatchCache(active []gpudecode.BatchSequence, prompts [][]int32) error {
	_, err := d.prefill(active, prompts, true)
	return err
}

func (d *singleDecoder) prefill(active []gpudecode.BatchSequence, prompts [][]int32, cacheOnly bool) ([]int32, error) {
	if len(active) != 1 || len(prompts) != 1 || d.seq == nil || active[0] != d.seq {
		return nil, fmt.Errorf("nlp/gpu: invalid single-decoder prefill")
	}
	tokens := make([]int, len(prompts[0]))
	for i, id := range prompts[0] {
		tokens[i] = int(id)
	}
	var row []float32
	var err error
	switch {
	case cacheOnly && len(d.seq.branch) > 0 && d.dec.nemotronH.snapshotBytes > 0:
		if err := d.dec.validatePrefill(tokens, d.seq.pos); err != nil {
			return nil, err
		}
		err = d.dec.nemotronH.stepWithCheckpoints(tokens, d.seq.pos, true, true, nil, d.seq)
	case !cacheOnly:
		row, err = d.dec.StepNLast(tokens, d.seq.pos)
	case d.seq.pos == 0:
		err = d.dec.prefillCache(tokens)
	default:
		err = d.dec.runPrefill(tokens, d.seq.pos, true, true, nil)
	}
	if err != nil {
		return nil, err
	}
	d.seq.pos += len(tokens)
	if cacheOnly {
		return nil, nil
	}
	return []int32{int32(sampling.Argmax(row))}, nil
}

type singleLogits struct{ row []float32 }

func (s singleLogits) Rows() int { return 1 }
func (s singleLogits) Cols() int { return len(s.row) }
func (s singleLogits) Free()     {}
func (s singleLogits) DownloadF32(dst []float32) error {
	if len(dst) != len(s.row) {
		return fmt.Errorf("nlp/gpu: invalid logits destination")
	}
	copy(dst, s.row)
	return nil
}
func (s singleLogits) ToHost() (*tensor.Tensor, error) {
	return tensor.WrapFloat32(tensor.Shape{1, len(s.row)}, s.row), nil
}
