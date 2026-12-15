package gguf

import (
	"crypto/sha256"
	"encoding/binary"
	"errors"
	"hash"
	"os"
)

type fingerprintPart struct {
	path       string
	info       os.FileInfo
	mapped     []byte
	dataOffset int64
}

// Fingerprint identifies a live checkpoint by hashing each shard's length, header,
// tensor table, and the first and last MiB of tensor data. It reads no other weights.
// Call it before Close. A fingerprint identifies a calibration input, rather than
// verifying the integrity of every byte in the file.
func (h *RawFileHandle) Fingerprint() ([sha256.Size]byte, error) {
	if h == nil || h.owner == nil || len(h.owner.parts) == 0 {
		return [sha256.Size]byte{}, errors.New("gguf: checkpoint fingerprint unavailable")
	}
	digest := fingerprintHash{Hash: sha256.New()}
	for _, part := range h.owner.parts {
		if err := part.hash(&digest); err != nil {
			return [sha256.Size]byte{}, err
		}
	}
	return [sha256.Size]byte(digest.Sum(nil)), nil
}

// Reuse the header and buffered I/O scratch across all shards. Mapped
// checkpoints feed their sampled byte ranges directly to SHA-256.
type fingerprintHash struct {
	hash.Hash
	header [16]byte
	buf    []byte
}

func (p fingerprintPart) hash(digest *fingerprintHash) error {
	size := int64(len(p.mapped))
	var file *os.File
	if p.mapped == nil {
		var err error
		file, err = os.Open(p.path)
		if err != nil {
			return err
		}
		defer file.Close()
		info, err := file.Stat()
		if err != nil {
			return err
		}
		if !os.SameFile(info, p.info) || info.Size() != p.info.Size() || !info.ModTime().Equal(p.info.ModTime()) {
			return errors.New("gguf: checkpoint changed since open")
		}
		size = info.Size()
	}
	if p.dataOffset < 0 || p.dataOffset > size {
		return errors.New("gguf: invalid checkpoint tensor offset")
	}
	binary.LittleEndian.PutUint64(digest.header[:8], uint64(size))
	binary.LittleEndian.PutUint64(digest.header[8:], uint64(p.dataOffset))
	digest.Write(digest.header[:])
	const sample = 1 << 20
	head := p.dataOffset + min(sample, size-p.dataOffset)
	tail := max(head, size-sample)
	if p.mapped != nil {
		digest.Write(p.mapped[:head])
		digest.Write(p.mapped[tail:])
		return nil
	}
	if err := digest.writeRange(file, 0, head); err != nil {
		return err
	}
	return digest.writeRange(file, tail, size)
}

func (d *fingerprintHash) writeRange(file *os.File, start, end int64) error {
	if d.buf == nil {
		d.buf = make([]byte, 32<<10)
	}
	for start < end {
		chunk := d.buf[:min(int64(len(d.buf)), end-start)]
		if _, err := file.ReadAt(chunk, start); err != nil {
			return err
		}
		d.Write(chunk)
		start += int64(len(chunk))
	}
	return nil
}
