package gguf

import (
	"bytes"
	"errors"
	"fmt"
	"io"
	"os"
	"unsafe"
)

// TensorReader reads tensor bytes from the files of a checkpoint without
// touching its memory mapping. Use it for weights that do not stay resident:
// several explicit reads at once are much faster than page faults, and they
// do not fill the page cache where the system allows that.
//
// Sections can be read concurrently. Keep the handle open while reading.
type TensorReader struct {
	tensors map[string]QuantTensor
	files   []mappedFile
}

type mappedFile struct {
	file   *os.File
	mapped []byte
}

// OpenTensorReader opens the checkpoint files for reading. It fails if a file
// was replaced or modified since the handle was opened.
func (h *RawFileHandle) OpenTensorReader() (*TensorReader, error) {
	if h == nil || h.RawFile == nil {
		return nil, errors.New("gguf: no checkpoint to read tensors from")
	}
	r := &TensorReader{tensors: h.Tensors}
	if h.owner == nil {
		return r, nil
	}
	for _, part := range h.owner.parts {
		if part.mapped == nil || part.path == "" {
			continue // its tensors are in memory
		}
		f, err := part.open()
		if err != nil {
			return nil, errors.Join(err, r.Close())
		}
		disableFileCache(f)
		r.files = append(r.files, mappedFile{f, part.mapped})
	}
	return r, nil
}

// open returns the file of the part if it is still the one that was parsed.
func (p fingerprintPart) open() (*os.File, error) {
	f, err := os.Open(p.path)
	if err != nil {
		return nil, err
	}
	info, err := f.Stat()
	if err != nil {
		return nil, errors.Join(err, f.Close())
	}
	if !os.SameFile(info, p.info) || info.Size() != p.info.Size() || !info.ModTime().Equal(p.info.ModTime()) {
		return nil, errors.Join(errors.New("gguf: checkpoint changed since open"), f.Close())
	}
	return f, nil
}

// Section returns the bytes of a tensor in their stored format. A tensor that
// was loaded into memory is read from there.
func (r *TensorReader) Section(name string) (*io.SectionReader, error) {
	t, ok := r.tensors[name]
	if !ok {
		return nil, fmt.Errorf("gguf: no tensor %q", name)
	}
	size := int64(len(t.Data))
	if size > 0 {
		addr := uintptr(unsafe.Pointer(unsafe.SliceData(t.Data)))
		for _, f := range r.files {
			base := uintptr(unsafe.Pointer(unsafe.SliceData(f.mapped)))
			if addr >= base && addr-base < uintptr(len(f.mapped)) {
				return io.NewSectionReader(f.file, int64(addr-base), size), nil
			}
		}
	}
	return io.NewSectionReader(bytes.NewReader(t.Data), 0, size), nil
}

// Close closes the files. Sections must not be used afterwards.
func (r *TensorReader) Close() error {
	var err error
	for _, f := range r.files {
		err = errors.Join(err, f.file.Close())
	}
	r.files = nil
	return err
}
