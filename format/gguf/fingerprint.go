package gguf

import (
	"bytes"
	"crypto/sha256"
	"encoding/binary"
	"errors"
	"hash"
	"io"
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
	digest := sha256.New()
	for _, part := range h.owner.parts {
		if err := part.hash(digest); err != nil {
			return [sha256.Size]byte{}, err
		}
	}
	return [sha256.Size]byte(digest.Sum(nil)), nil
}

func (p fingerprintPart) hash(digest hash.Hash) error {
	if p.mapped != nil {
		return p.hashSections(digest, bytes.NewReader(p.mapped), int64(len(p.mapped)))
	}
	file, err := os.Open(p.path)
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
	return p.hashSections(digest, file, info.Size())
}

func (p fingerprintPart) hashSections(digest hash.Hash, data io.ReaderAt, size int64) error {
	if p.dataOffset < 0 || p.dataOffset > size {
		return errors.New("gguf: invalid checkpoint tensor offset")
	}
	header := binary.LittleEndian.AppendUint64(nil, uint64(size))
	header = binary.LittleEndian.AppendUint64(header, uint64(p.dataOffset))
	digest.Write(header)
	const sample = 1 << 20
	head := min(size, p.dataOffset+min(sample, size-p.dataOffset))
	if _, err := io.CopyN(digest, io.NewSectionReader(data, 0, head), head); err != nil {
		return err
	}
	tail := max(head, size-sample)
	_, err := io.CopyN(digest, io.NewSectionReader(data, tail, size-tail), size-tail)
	return err
}
