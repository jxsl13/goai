package gguf

import (
	"errors"
	"fmt"
	"io/fs"
	"os"
	"path/filepath"
	"slices"
	"strings"
)

// pleTensor is the per-layer token embedding table some models (Gemma 3n,
// Gemma 4) ship as a separate GGUF.
const pleTensor = "per_layer_token_embd.weight"

// OpenRawModel opens an ordinary GGUF or a numbered GGUF model beginning at
// its first shard (name-00001-of-NNNNN.gguf). Metadata comes from the first
// shard, which may contain no tensors. The optional load mode applies to
// every file and defaults to LoadAuto. Keep the handle open while using its
// tensor bytes.
func OpenRawModel(path string, modes ...LoadMode) (*RawFileHandle, error) {
	return OpenRawModelShards(path, nil, modes...)
}

// OpenRawModelShards is [OpenRawModel] with extra shard paths, as llama.cpp's
// --shard. A path whose file name is one of the model's numbered shards
// replaces the file beside the first shard, so shards may live in other
// directories. Any other path is an extra GGUF whose tensors are added to
// the model; an extra holding only the per-layer embedding table replaces
// the model's own, and the numbered shard that held it may then be missing.
// When the first shard is not named name-00001-of-NNNNN.gguf, shards must
// list the remaining numbered shards in order.
func OpenRawModelShards(path string, shards []string, modes ...LoadMode) (_ *RawFileHandle, err error) {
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
	var given []string
	for _, shard := range shards {
		if shard != path && !slices.Contains(given, shard) {
			given = append(given, shard)
		}
	}
	first, err := openRawFile(path, mode)
	if err != nil {
		return nil, err
	}
	rawCount, split := first.Metadata["split.count"]
	if !split && first.Metadata["split.no"] == nil && first.Metadata["split.tensors.count"] == nil && len(given) == 0 {
		return first, nil
	}

	parts := []*RawFileHandle{first}
	var extraParts []*RawFileHandle
	closeParts := func() error {
		var result error
		for _, part := range append(parts, extraParts...) {
			result = errors.Join(result, part.Close())
		}
		return result
	}
	defer func() {
		if err != nil {
			err = errors.Join(err, closeParts())
		}
	}()

	count := uint16(1)
	if split {
		c, ok := rawCount.(uint16)
		if !ok || c == 0 {
			return nil, fmt.Errorf("gguf: invalid split.count in %q", path)
		}
		count = c
	}
	var total int32
	backbone, extras := []string(nil), given
	if count == 1 {
		if index := first.Metadata["split.no"]; index != nil && index != uint16(0) {
			return nil, fmt.Errorf("gguf: invalid split.no in %q", path)
		}
		if n := first.Metadata["split.tensors.count"]; n != nil && n != int32(len(first.Tensors)) {
			return nil, fmt.Errorf("gguf: inconsistent split.tensors.count in %q", path)
		}
		if len(extras) == 0 {
			return first, nil
		}
	} else {
		if first.Metadata["split.no"] != uint16(0) {
			return nil, fmt.Errorf("gguf: expected first shard at %q", path)
		}
		t, ok := first.Metadata["split.tensors.count"].(int32)
		if !ok || t < 0 {
			return nil, fmt.Errorf("gguf: invalid split.tensors.count in %q", path)
		}
		total = t
		if stem, ok := strings.CutSuffix(path, fmt.Sprintf("-00001-of-%05d.gguf", count)); ok {
			for i := 1; i < int(count); i++ {
				backbone = append(backbone, fmt.Sprintf("%s-%05d-of-%05d.gguf", stem, i+1, count))
			}
			extras = nil
			for _, shard := range given {
				// A given shard with a numbered shard's file name replaces it.
				replaced := false
				for i, name := range backbone {
					if filepath.Base(name) == filepath.Base(shard) {
						backbone[i], replaced = shard, true
						break
					}
				}
				if !replaced {
					extras = append(extras, shard)
				}
			}
		} else if len(given) == int(count)-1 {
			backbone, extras = given, nil
		} else if len(given) == 0 {
			return nil, fmt.Errorf("gguf: %q does not name the first of %d shards", path, count)
		} else {
			return nil, fmt.Errorf("gguf: given %d shards, but %q declares %d", len(given)+1, path, count)
		}
	}

	// Open the extras first: a per-layer embedding table among them lets its
	// numbered shard be missing.
	pleOnly := func(part *RawFileHandle) bool {
		_, ok := part.Tensors[pleTensor]
		return ok && len(part.Tensors) == 1
	}
	externalPLE := false
	for _, name := range extras {
		part, err := openRawFile(name, mode)
		if err != nil {
			return nil, fmt.Errorf("gguf: open extra shard: %w", err)
		}
		extraParts = append(extraParts, part)
		externalPLE = externalPLE || pleOnly(part)
	}

	skipped := 0
	backboneTensors := len(first.Tensors)
	for i, name := range backbone {
		index := i + 1
		if externalPLE {
			if _, err := os.Stat(name); errors.Is(err, fs.ErrNotExist) {
				skipped++
				continue
			}
		}
		part, err := openRawFile(name, mode)
		if err != nil {
			return nil, fmt.Errorf("gguf: open shard %d: %w", index+1, err)
		}
		if part.Version != first.Version || part.Metadata["split.no"] != uint16(index) {
			return nil, errors.Join(fmt.Errorf("gguf: inconsistent version or split.no in %q", name), part.Close())
		}
		if n := part.Metadata["split.count"]; n != nil && n != count {
			return nil, errors.Join(fmt.Errorf("gguf: inconsistent split.count in %q", name), part.Close())
		}
		if n := part.Metadata["split.tensors.count"]; n != nil && n != total {
			return nil, errors.Join(fmt.Errorf("gguf: inconsistent split.tensors.count in %q", name), part.Close())
		}
		if externalPLE && pleOnly(part) {
			// The external table replaces this shard's.
			skipped++
			if err := part.Close(); err != nil {
				return nil, err
			}
			continue
		}
		parts = append(parts, part)
		backboneTensors += len(part.Tensors)
		for key, t := range part.Tensors {
			if _, exists := first.Tensors[key]; exists {
				return nil, fmt.Errorf("gguf: duplicate tensor %q in %q", key, name)
			}
			first.Tensors[key] = t
		}
	}

	// Validate the numbered tensors before extras can hide a missing weight.
	// A replacement table can account for one absent tensor only when the
	// numbered shards did not already provide the table.
	_, hasPLE := first.Tensors[pleTensor]
	if skipped > 0 && (skipped != 1 || hasPLE || backboneTensors+1 != int(total)) {
		return nil, fmt.Errorf("gguf: incomplete model: %d shard(s) skipped, %d of %d tensors found in the numbered shards", skipped, backboneTensors, total)
	}
	if count > 1 && skipped == 0 && backboneTensors != int(total) {
		return nil, fmt.Errorf("gguf: found %d tensors in %d shards, expected %d", backboneTensors, count, total)
	}

	fromExtra := make(map[string]bool)
	for i, part := range extraParts {
		override := pleOnly(part)
		for key, t := range part.Tensors {
			if _, exists := first.Tensors[key]; exists && (!override || fromExtra[key]) {
				return nil, fmt.Errorf("gguf: duplicate tensor %q in %q", key, extras[i])
			}
			first.Tensors[key] = t
			fromExtra[key] = true
		}
	}
	parts = append(parts, extraParts...)
	extraParts = nil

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
