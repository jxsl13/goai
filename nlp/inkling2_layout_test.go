package nlp

import "testing"

func inkling2MiniMetadata() map[string]any {
	meta := map[string]any{"general.architecture": inkling2Architecture}
	const prefix = inkling2Architecture + "."
	for key, value := range map[string]uint32{
		"context_length": 1048576, "embedding_length": 2304, "block_count": 24,
		"vocab_size": 201024, "vocab_size_unpadded": 200058, "expert_count": 128,
		"loop.start": 6, "loop.end": 18, "loop.count": 3, "loop.gate_rank": 64,
		"attn_res.block_size": 6, "shortconv.l_cache": 4, "attention.sliding_window": 1024,
		"attention.relative_length": 16, "attention.relative_extent": 1024, "attention.log_scale_floor": 8192,
		"expert_feed_forward_length": 1152, "expert_used_count": 8,
		"attention.key_length": 128, "attention.key_length_swa": 128,
		"attention.value_length": 128, "attention.value_length_swa": 128,
	} {
		meta[prefix+key] = value
	}
	for key, value := range map[string]float32{
		"attention.layer_norm_rms_epsilon": 1e-6, "attention.qk_clip": 22.627417,
		"attention.relative_clip": 8, "attention.log_scale_alpha": 0.1,
		"activation.situ_beta": 4, "activation.situ_linear_beta": 25,
		"expert_weights_scale": 8, "final_logit_softcapping": 30,
	} {
		meta[prefix+key] = value
	}
	heads, kvHeads, sliding := make([]any, 24), make([]any, 24), make([]any, 24)
	for i := range heads {
		heads[i], kvHeads[i], sliding[i] = uint32(24), uint32(8), i%6 != 5
	}
	meta[prefix+"attention.head_count"] = heads
	meta[prefix+"attention.head_count_kv"] = kvHeads
	meta[prefix+"attention.sliding_window_pattern"] = sliding
	return meta
}

func TestInkling2MiniLayout(t *testing.T) {
	c, err := inkling2LayoutFromGGUF(inkling2MiniMetadata())
	if err != nil {
		t.Fatal(err)
	}
	if len(c.physical) != 24 || len(c.visits) != 48 {
		t.Fatalf("got %d weight layers and %d visits", len(c.physical), len(c.visits))
	}
	seen := make([]bool, len(c.visits))
	sliding, full := 0, 0
	for _, v := range c.visits {
		if seen[v.cacheSlot] {
			t.Fatalf("state slot %d is shared", v.cacheSlot)
		}
		seen[v.cacheSlot] = true
		layer := c.physical[v.layer]
		if layer.heads*layer.headDim != 3072 || layer.kvHeads*layer.headDim != 1024 || layer.topK != 8 {
			t.Fatalf("wrong projection geometry: %+v", layer)
		}
		if layer.window == 1024 {
			sliding++
		} else {
			full++
		}
	}
	if sliding != 40 || full != 8 || c.visits[6] != (inkling2Visit{6, 6, 0}) ||
		c.visits[18] != (inkling2Visit{6, 24, 1}) || c.visits[30] != (inkling2Visit{6, 36, 2}) ||
		c.visits[42] != (inkling2Visit{18, 18, -1}) {
		t.Fatalf("unexpected execution order, %d sliding and %d full: %+v", sliding, full, c.visits)
	}
}

func TestInkling2RejectsMalformedLayout(t *testing.T) {
	for key, value := range map[string]any{
		"loop.count": uint32(1 << 31), "loop.start": uint32(7),
		"attention.head_count_kv": uint32(7), "shortconv.l_cache": uint32(1),
		"attention.sliding_window_pattern": []any{true}, "attention.value_length": uint32(256),
	} {
		t.Run(key, func(t *testing.T) {
			meta := inkling2MiniMetadata()
			meta[inkling2Architecture+"."+key] = value
			if _, err := inkling2LayoutFromGGUF(meta); err == nil {
				t.Fatalf("accepted %s = %v", key, value)
			}
		})
	}
}
