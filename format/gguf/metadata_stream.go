package gguf

import (
	"bufio"
	"io"
	"strings"
)

// longStreamString reads bounded blocks before allocating the final string, so
// a length claim alone cannot allocate megabytes or expand the reader's scratch.
func (rd *reader) longStreamString(n int) (string, error) {
	parts, err := rd.streamBlocks(n, n)
	if err != nil {
		return "", err
	}
	var out strings.Builder
	out.Grow(n)
	for _, part := range parts {
		out.Write(part)
	}
	return out.String(), nil
}

// streamStringArray stages completed items in small groups until the claimed count
// has been verified. Each string owns its contents independently.
func (rd *reader) streamStringArray(count int) ([]any, error) {
	const groupSize = 512
	var groups [][]any
	buffered, _ := rd.r.(*bufio.Reader)
	for remaining := count; remaining > 0; {
		group := make([]any, min(remaining, groupSize))
		for i := 0; i < len(group); {
			if buffered != nil && buffered.Buffered() >= 8 {
				// Peek only at already buffered bytes. Incomplete or invalid records
				// go through str so its error and the caller's logical cursor agree.
				data, _ := buffered.Peek(buffered.Buffered())
				used := 0
				for i < len(group) && len(data)-used >= 8 {
					size, err := stringRecordSize(data[used:])
					if err != nil {
						break
					}
					group[i] = string(data[used+8 : used+size])
					used += size
					i++
				}
				if used != 0 {
					buffered.Discard(used)
					rd.n += int64(used)
					continue
				}
			}
			v, err := rd.str()
			if err != nil {
				return nil, err
			}
			group[i] = v
			i++
		}
		groups = append(groups, group)
		remaining -= len(group)
	}
	out := make([]any, 0, count)
	for _, group := range groups {
		out = append(out, group...)
	}
	return out, nil
}

// streamBlocks reads only bytes belonging to the current value or array. It
// limits allocations from unverified lengths and returns the same short-read
// error as individual io.ReadFull calls of width bytes.
func (rd *reader) streamBlocks(size, width int) ([][]byte, error) {
	const blockSize = 8 << 10
	var blocks [][]byte
	for received := 0; received < size; {
		chunk := make([]byte, min(blockSize, size-received))
		for pos := 0; pos < len(chunk); {
			n, err := rd.r.Read(chunk[pos:])
			pos += n
			received += n
			rd.n += int64(n)
			// Like io.ReadFull, a completed scalar takes precedence over an error
			// returned with its last bytes. An empty read never completed a scalar.
			if err == nil || received == size || (n > 0 && received%width == 0) {
				continue
			}
			if err == io.EOF {
				err = shortRead(received % width)
			}
			return nil, err
		}
		blocks = append(blocks, chunk)
	}
	return blocks, nil
}

func (rd *reader) streamFixedArray(et uint32, count, width int) ([]any, error) {
	blocks, err := rd.streamBlocks(count*width, width)
	if err != nil {
		return nil, err
	}
	out := make([]any, 0, count)
	var local reader
	for _, b := range blocks {
		local.mapped = b
		local.n = 0
		for range len(b) / width {
			v, err := local.value(et)
			if err != nil {
				return nil, err
			}
			out = append(out, v)
		}
	}
	return out, nil
}
