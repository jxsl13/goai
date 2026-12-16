// Package litertlm reads LiteRT-LM v1 model bundles without a LiteRT runtime.
// Opening a bundle reads only the header. Section data is read on demand.
//
// In plain terms, inspect the contents of a model file and recover its tokenizer
// without loading all its weights or executing the model.
//
// Further reading: [LiteRT-LM header schema] and [TFLite model schema].
//
// [LiteRT-LM header schema]: https://github.com/google-ai-edge/LiteRT-LM/blob/main/schema/core/litertlm_header_schema.fbs
// [TFLite model schema]: https://github.com/tensorflow/tensorflow/blob/master/tensorflow/compiler/mlir/lite/schema/schema.fbs
package litertlm

import (
	"bytes"
	"compress/zlib"
	"errors"
	"fmt"
	"io"
	"math"
	"os"
)

// Kind identifies a section in the LiteRT-LM header schema.
type Kind uint8

// Section types defined by the LiteRT-LM v1 schema.
const (
	Binary               Kind = 1
	TFLiteModel          Kind = 3
	SentencePiece        Kind = 4
	LLMMetadata          Kind = 5
	HuggingFaceZlib      Kind = 6
	TFLiteWeights        Kind = 7
	EmbeddingMetadata    Kind = 8
	ExecutorMetadata     Kind = 9
	TextToSpeechMetadata Kind = 10
	SpeechToTextMetadata Kind = 11
	TextToImageMetadata  Kind = 12
	AnyToAnyMetadata     Kind = 13
)

// Section describes one half-open range in a bundle.
type Section struct {
	Kind       Kind           // Section payload format.
	Begin, End int64          // Absolute start and exclusive end in bytes.
	Items      map[string]any // Section-specific attributes.
	data       *io.SectionReader
}

// Reader returns an independent view bounded to the section.
func (s Section) Reader() *io.SectionReader {
	if s.data == nil {
		return io.NewSectionReader(bytes.NewReader(nil), 0, 0)
	}
	return io.NewSectionReader(s.data, 0, s.data.Size())
}

// File contains the version triple, system attributes and ordered sections.
// Attributes preserve the scalar types declared in the FlatBuffer.
type File struct {
	Version  [3]uint32      // Major, minor and patch versions.
	System   map[string]any // System metadata.
	Sections []Section      // Payloads in file order.
	file     *os.File
}

// Open opens a local bundle. Close it after using its sections.
func Open(path string) (*File, error) {
	r, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	stat, err := r.Stat()
	if err != nil {
		r.Close()
		return nil, err
	}
	f, err := Read(r, stat.Size())
	if err != nil {
		r.Close()
		return nil, err
	}
	f.file = r
	return f, nil
}

// Close releases a file opened by Open. Read leaves ownership with its caller.
func (f *File) Close() error {
	if f.file != nil {
		return f.file.Close()
	}
	return nil
}

// Read reads a bundle index from size bytes of r. Keep r open while using the sections.
func Read(r io.ReaderAt, size int64) (*File, error) {
	const block = 16 << 10
	var prefix [32]byte
	if size < 32 {
		return nil, io.ErrUnexpectedEOF
	}
	if _, err := r.ReadAt(prefix[:], 0); err != nil {
		return nil, err
	}
	if string(prefix[:8]) != "LITERTLM" {
		return nil, errors.New("litertlm: invalid magic")
	}
	f := new(File)
	for i := range f.Version {
		f.Version[i] = le.Uint32(prefix[8+4*i:])
	}
	if f.Version[0] != 1 {
		return nil, fmt.Errorf("litertlm: unsupported version %v", f.Version)
	}
	end := int64(le.Uint64(prefix[24:]))
	if end < 36 || end > block || end > size {
		return nil, errors.New("litertlm: invalid header end")
	}
	fb := flat{r: io.NewSectionReader(r, 32, end-32), size: end - 32, budget: 1 << 20}
	root := fb.tableAt(0)
	system := root.child(0)
	if system.pos != 0 && system.field(0, 4) == 0 {
		return nil, errFlat
	}
	f.System = attributes(system)
	sections := root.child(1)
	if fb.err != nil {
		return nil, fb.err
	}
	err := sections.each(0, func(i int, t table) error {
		s := Section{
			Kind: Kind(t.num(3, 1)), Items: attributes(t),
			Begin: int64(t.num(1, 8)), End: int64(t.num(2, 8)),
		}
		if fb.err != nil {
			return fb.err
		}
		if s.Begin < end || s.Begin%block != 0 || s.End <= s.Begin || s.End > size || s.Kind == 0 {
			return fmt.Errorf("litertlm: invalid section %d range or type", i)
		}
		s.data = io.NewSectionReader(r, s.Begin, s.End-s.Begin)
		f.Sections = append(f.Sections, s)
		end = s.End
		return nil
	})
	if err != nil {
		return nil, err
	}
	if len(f.Sections) == 0 {
		return nil, errors.New("litertlm: no sections")
	}
	return f, nil
}

func attributes(t table) map[string]any {
	var out map[string]any
	err := t.each(0, func(_ int, p table) error {
		key := p.text(0)
		v := p.child(2)
		if _, dup := out[key]; dup || key == "" || v.pos == 0 {
			return errFlat
		}
		var value any
		switch p.num(1, 1) {
		case 1:
			value = uint8(v.num(0, 1))
		case 2:
			value = int8(v.num(0, 1))
		case 3:
			value = uint16(v.num(0, 2))
		case 4:
			value = int16(v.num(0, 2))
		case 5:
			value = uint32(v.num(0, 4))
		case 6:
			value = int32(v.num(0, 4))
		case 7:
			value = math.Float32frombits(uint32(v.num(0, 4)))
		case 8:
			value = v.num(0, 1) != 0
		case 9:
			value = v.text(0)
		case 10:
			value = v.num(0, 8)
		case 11:
			value = int64(v.num(0, 8))
		case 12:
			value = math.Float64frombits(v.num(0, 8))
		default:
			return errFlat
		}
		if out == nil {
			out = make(map[string]any)
		}
		out[key] = value
		return nil
	})
	if err != nil {
		t.f.err = err
	}
	return out
}

// Tokenizer extracts a SentencePiece model or decompresses a Hugging Face
// tokenizer.json. Both forms are limited to 128 MiB of decoded data.
func (s Section) Tokenizer() ([]byte, error) {
	const limit = 128 << 20
	switch s.Kind {
	case SentencePiece:
		if s.data == nil || s.data.Size() > limit {
			return nil, errors.New("litertlm: oversized SentencePiece tokenizer")
		}
		data := make([]byte, s.data.Size())
		_, err := io.ReadFull(s.Reader(), data)
		return data, err
	case HuggingFaceZlib:
		r := s.Reader()
		var header [8]byte
		if _, err := io.ReadFull(r, header[:]); err != nil {
			return nil, err
		}
		size := le.Uint64(header[:])
		if size == 0 || size > limit {
			return nil, errors.New("litertlm: invalid tokenizer length")
		}
		z, err := zlib.NewReader(r)
		if err != nil {
			return nil, err
		}
		defer z.Close()
		var dst bytes.Buffer
		// Avoid repeated growth for typical tokenizers without trusting a
		// large length supplied by a tiny compressed input.
		if size <= 32<<20 && size/16 <= uint64(r.Size()) {
			dst.Grow(int(size) + 512)
		}
		if _, err = io.Copy(&dst, io.LimitReader(z, int64(size)+1)); err != nil {
			return nil, err
		}
		if uint64(dst.Len()) != size {
			return nil, errors.New("litertlm: tokenizer length mismatch")
		}
		return dst.Bytes(), nil
	default:
		return nil, errors.New("litertlm: expected a tokenizer section")
	}
}
