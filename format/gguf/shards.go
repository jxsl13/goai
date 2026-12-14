package gguf

import (
	"errors"
	"fmt"
	"strings"
)

// OpenRawModel opens an ordinary GGUF or a numbered GGUF model beginning at
// its first shard (name-00001-of-NNNNN.gguf). Metadata comes from the first
// shard, which may contain no tensors. The optional load mode applies to
// every file and defaults to LoadAuto. Keep the handle open while using its
// tensor bytes.
func OpenRawModel(path string, modes ...LoadMode) (_ *RawFileHandle, err error) {
	mode := LoadAuto
	if len(modes) > 1 {
		return nil, fmt.Errorf("gguf: specify at most one checkpoint load mode")
	}
	if len(modes) == 1 {
		mode = modes[0]
		if mode > LoadBuffered {
			return nil, fmt.Errorf("gguf: invalid checkpoint load mode %d", mode)
		}
	}
	first, err := openRawFile(path, mode)
	if err != nil {
		return nil, err
	}
	rawCount, split := first.Metadata["split.count"]
	if !split && first.Metadata["split.no"] == nil && first.Metadata["split.tensors.count"] == nil {
		return first, nil
	}

	parts := []*RawFileHandle{first}
	closeParts := func() error {
		var result error
		for _, part := range parts {
			result = errors.Join(result, part.Close())
		}
		return result
	}
	defer func() {
		if err != nil {
			err = errors.Join(err, closeParts())
		}
	}()

	count, ok := rawCount.(uint16)
	if !ok || count == 0 {
		return nil, fmt.Errorf("gguf: invalid split.count in %q", path)
	}
	if count == 1 {
		if index := first.Metadata["split.no"]; index != nil && index != uint16(0) {
			return nil, fmt.Errorf("gguf: invalid split.no in %q", path)
		}
		if n := first.Metadata["split.tensors.count"]; n != nil && n != int32(len(first.Tensors)) {
			return nil, fmt.Errorf("gguf: inconsistent split.tensors.count in %q", path)
		}
		return first, nil
	}
	if first.Metadata["split.no"] != uint16(0) {
		return nil, fmt.Errorf("gguf: expected first shard at %q", path)
	}
	total, ok := first.Metadata["split.tensors.count"].(int32)
	if !ok || total < 0 {
		return nil, fmt.Errorf("gguf: invalid split.tensors.count in %q", path)
	}
	stem, ok := strings.CutSuffix(path, fmt.Sprintf("-00001-of-%05d.gguf", count))
	if !ok {
		return nil, fmt.Errorf("gguf: %q does not name the first of %d shards", path, count)
	}
	for i := 1; i < int(count); i++ {
		name := fmt.Sprintf("%s-%05d-of-%05d.gguf", stem, i+1, count)
		part, err := openRawFile(name, mode)
		if err != nil {
			return nil, fmt.Errorf("gguf: open shard %d: %w", i+1, err)
		}
		parts = append(parts, part)
		if part.Version != first.Version || part.Metadata["split.no"] != uint16(i) {
			return nil, fmt.Errorf("gguf: inconsistent version or split.no in %q", name)
		}
		if n := part.Metadata["split.count"]; n != nil && n != count {
			return nil, fmt.Errorf("gguf: inconsistent split.count in %q", name)
		}
		if n := part.Metadata["split.tensors.count"]; n != nil && n != total {
			return nil, fmt.Errorf("gguf: inconsistent split.tensors.count in %q", name)
		}
		for key, t := range part.Tensors {
			if _, exists := first.Tensors[key]; exists {
				return nil, fmt.Errorf("gguf: duplicate tensor %q in %q", key, name)
			}
			first.Tensors[key] = t
		}
	}
	if len(first.Tensors) != int(total) {
		return nil, fmt.Errorf("gguf: found %d tensors in %d shards, expected %d", len(first.Tensors), count, total)
	}
	owner := &rawFileOwner{release: closeParts}
	for _, part := range parts {
		if part.owner != nil {
			owner.mappings = append(owner.mappings, part.owner.mappings...)
			owner.parts = append(owner.parts, part.owner.parts...)
		}
	}
	if len(owner.parts) != len(parts) {
		owner.parts = nil
	}
	return &RawFileHandle{RawFile: first.RawFile, owner: owner}, nil
}
