package gpu

import (
	"fmt"

	"github.com/jxsl13/goai/backend/gpudecode"
)

// canTruncate reports whether truncateSequence can roll back this model:
// attention-only models can, recurrent ones cannot.
func (b *batchedMetalDecoder) canTruncate() bool {
	b.mu.Lock()
	defer b.mu.Unlock()
	return b.model != nil && b.model.qwen35 == nil && b.mtp == nil
}

// truncateSequence drops the tokens of seq after the first n, so a draft
// model can discard the guesses its target rejected. Only attention state
// rolls back this way: a recurrent model's state would need replaying.
// The KV rows past n stay allocated and are overwritten by the next tokens.
func (b *batchedMetalDecoder) truncateSequence(seq gpudecode.BatchSequence, n int) error {
	b.mu.Lock()
	defer b.mu.Unlock()
	s, ok := seq.(*metalBatchSequence)
	if !ok || s == nil || s.decoder != b || b.model == nil || b.slots[s.slot] != s {
		return fmt.Errorf("nlp/gpu: sequence does not belong to this Metal decoder")
	}
	if b.model.qwen35 != nil || s.mtp != nil {
		return fmt.Errorf("nlp/gpu: a recurrent Metal sequence cannot be truncated")
	}
	if n < 0 || n > s.length || n < s.cachedBlocks*metalKVPageTokens {
		return fmt.Errorf("nlp/gpu: cannot truncate a %d-token Metal sequence to %d tokens", s.length, n)
	}
	b.dropNextDecode()
	if n < s.promptTail.length {
		s.promptTail = metalPrefixDigest{}
	}
	s.length = n
	return nil
}
