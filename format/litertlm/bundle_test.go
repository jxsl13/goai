package litertlm

import (
	"bytes"
	"compress/zlib"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"slices"
	"testing"
)

// Small independent forward builder for the test fixtures. Each nonzero
// field gets an eight-byte slot. No model or network is needed for tests.
type fixture []byte

func (b *fixture) space(n int) int {
	p := len(*b)
	*b = append(*b, make([]byte, n)...)
	return p
}
func (b fixture) link(at, to int) { le.PutUint32(b[at:], uint32(to-at)) }
func (b *fixture) table(at, n int) []int {
	v := b.space(4 + n*2)
	base := b.space(4 + n*8)
	b.link(at, base)
	le.PutUint16((*b)[v:], uint16(base-v))
	le.PutUint16((*b)[v+2:], uint16(4+n*8))
	le.PutUint32((*b)[base:], uint32(base-v))
	fields := make([]int, n)
	for i := range fields {
		fields[i] = base + 4 + i*8
		le.PutUint16((*b)[v+4+2*i:], uint16(fields[i]-base))
	}
	return fields
}
func (b *fixture) vec(at, n, width int) int {
	v := b.space(4 + n*width)
	b.link(at, v)
	le.PutUint32((*b)[v:], uint32(n))
	return v + 4
}
func (b *fixture) text(at int, s string) {
	p := b.vec(at, len(s), 1)
	copy((*b)[p:], s)
	b.space(1)
}

func graphFixture() []byte {
	b := make(fixture, 8)
	copy(b[4:], "TFL3")
	root := b.table(0, 5)
	b[root[0]] = 3
	pos := b.vec(root[4], 1, 4)
	buf := b.table(pos, 1)
	data := b.vec(buf[0], 2, 1)
	copy(b[data:], []byte{0x13, 0x24})
	pos = b.vec(root[2], 1, 4)
	graph := b.table(pos, 5)
	b.text(graph[4], "decode")
	pos = b.vec(graph[0], 1, 4)
	x := b.table(pos, 5)
	b.text(x[3], "weight")
	b[x[1]] = 17
	shape := b.vec(x[0], 2, 4)
	b[shape], b[shape+4] = 2, 2
	q := b.table(x[4], 4)
	scale := b.vec(q[2], 1, 4)
	le.PutUint32(b[scale:], 0x3f000000)
	b.vec(q[3], 1, 8)
	return b
}

func bundleFixture() []byte {
	b := make(fixture, 36)
	copy(b, "LITERTLM")
	b[8] = 1
	root := b.table(32, 2)
	sys := b.table(root[0], 1)
	pair := b.table(b.vec(sys[0], 1, 4), 3)
	b.text(pair[0], "arch")
	b[pair[1]] = 9
	val := b.table(pair[2], 1)
	b.text(val[0], "test")
	sections := b.table(root[1], 1)
	pos := b.vec(sections[0], 3, 4)
	payloads := [][]byte{{10, 4, 18, 2, '<', 's', 18, 7, 10, 5, 10, 3, 1, 128, 1, 40, 64, 50, 2, 42, 0}, []byte("tokenizer"), graphFixture()}
	for i, kind := range []Kind{LLMMetadata, SentencePiece, TFLiteModel} {
		obj := b.table(pos+4*i, 4)
		b.vec(obj[0], 0, 4)
		start := (i + 1) << 14
		le.PutUint64(b[obj[1]:], uint64(start))
		le.PutUint64(b[obj[2]:], uint64(start+len(payloads[i])))
		b[obj[3]] = byte(kind)
	}
	le.PutUint64(b[24:], uint64(len(b)))
	for i, p := range payloads {
		b.space(((i + 1) << 14) - len(b))
		b = append(b, p...)
	}
	return b
}

func ExampleRead() {
	data := bundleFixture()
	var file *File
	file, err := Read(bytes.NewReader(data), int64(len(data)))
	if err != nil {
		panic(err)
	}
	defer file.Close()
	fmt.Println(file.System["arch"])
	sections := make(map[Kind]Section)
	for _, section := range file.Sections {
		sections[section.Kind] = section
	}
	for _, kind := range []Kind{LLMMetadata, SentencePiece, TFLiteModel} {
		section := sections[kind]
		switch kind {
		case LLMMetadata:
			var meta Metadata
			meta, err = section.Metadata()
			if err != nil {
				panic(err)
			}
			var token Token
			for _, token = range meta.Stop {
				fmt.Println(meta.MaxTokens, token.IDs)
			}
		case SentencePiece:
			b, err := section.Tokenizer()
			if err != nil {
				panic(err)
			}
			fmt.Println(string(b), section.Reader().Size())
		case TFLiteModel:
			err = section.Tensors(func(t Tensor) error {
				fmt.Println(t.Graph, t.Name, t.Shape, t.Scales)
				return nil
			})
			if err != nil {
				panic(err)
			}
		}
	}
	// Output:
	// test
	// 64 [1 128]
	// tokenizer 9
	// decode weight [2 2] [0.5]
}

func TestOpen(t *testing.T) {
	b := bundleFixture()
	name := filepath.Join(t.TempDir(), "example.litertlm")
	if err := os.WriteFile(name, b, 0600); err != nil {
		t.Fatal(err)
	}
	f, err := Open(name)
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	if f.Version != [3]uint32{1, 0, 0} || len(f.Sections) != 3 {
		t.Fatal(f)
	}
	s := f.Sections[2]
	stop := errors.New("stop")
	err = s.Tensors(func(x Tensor) error {
		data := make([]byte, 2)
		if _, err := s.Reader().ReadAt(data, x.Offset); err != nil || x.Length != 2 || x.Type != 17 || !bytes.Equal(data, []byte{0x13, 0x24}) {
			t.Fatal(x, err)
		}
		return stop
	})
	if !errors.Is(err, stop) {
		t.Fatal(err)
	}
	for _, cut := range []int{0, 31, 32, 63, len(b) - 1} {
		if _, err := Read(bytes.NewReader(b), int64(cut)); err == nil {
			t.Errorf("accepted %d bytes", cut)
		}
	}
	for _, at := range []int{0, 8, 24, 32, bytes.Index(b, le.AppendUint64(nil, 16384)), bytes.Index(b, le.AppendUint64(nil, 32768))} {
		bad := slices.Clone(b)
		le.PutUint32(bad[at:], 0xffffffff)
		if _, err := Read(bytes.NewReader(bad), int64(len(bad))); err == nil {
			t.Errorf("accepted corruption at %d", at)
		}
	}
}

func sectionOf(k Kind, b []byte) Section {
	return Section{Kind: k, End: int64(len(b)), data: io.NewSectionReader(bytes.NewReader(b), 0, int64(len(b)))}
}

func compressedTokenizer() []byte {
	const text = `{"model":{}}`
	var b bytes.Buffer
	b.Write(le.AppendUint64(nil, uint64(len(text))))
	z := zlib.NewWriter(&b)
	io.WriteString(z, text)
	z.Close()
	return b.Bytes()
}

func TestTokenizer(t *testing.T) {
	b := compressedTokenizer()
	if data, err := sectionOf(HuggingFaceZlib, b).Tokenizer(); err != nil || !json.Valid(data) {
		t.Fatal(string(data), err)
	}
	for _, size := range []uint64{0, 1, 13, 1 << 32} {
		le.PutUint64(b, size)
		if _, err := sectionOf(HuggingFaceZlib, b).Tokenizer(); err == nil {
			t.Fatalf("accepted size %d", size)
		}
	}
	b = compressedTokenizer()
	b[len(b)-1] ^= 1
	if _, err := sectionOf(HuggingFaceZlib, b).Tokenizer(); err == nil {
		t.Fatal("accepted corrupt checksum")
	}
}

func FuzzRead(f *testing.F) {
	b := bundleFixture()
	// Mutate the compact index without spending fuzz cycles on padding.
	f.Add(b[:le.Uint64(b[24:])])
	f.Add([]byte("LITERTLM"))
	f.Fuzz(func(t *testing.T, b []byte) {
		size := int64(len(b)) + 65536
		file, err := Read(bytes.NewReader(b), size)
		if err != nil {
			return
		}
		for _, s := range file.Sections {
			if s.Begin < 16384 || s.End < s.Begin || s.End > size {
				t.Fatal(s)
			}
		}
	})
}

func FuzzSection(f *testing.F) {
	f.Add(byte(TFLiteModel), graphFixture())
	f.Add(byte(HuggingFaceZlib), compressedTokenizer())
	f.Add(byte(LLMMetadata), []byte{10, 4, 18, 2, 65, 66})
	f.Fuzz(func(t *testing.T, k byte, b []byte) {
		s := sectionOf(Kind(k), b)
		switch s.Kind {
		case TFLiteModel:
			_ = s.Tensors(func(Tensor) error { return nil })
		case HuggingFaceZlib:
			_, _ = s.Tokenizer()
		case LLMMetadata:
			_, _ = s.Metadata()
		}
	})
}

func TestInvalidSections(t *testing.T) {
	for _, b := range [][]byte{{0}, {128}, {10, 255}, {18, 3, 10, 1, 128}, {34, 2, 29, 1}, {58, 1, 255}, {40, 128}} {
		if _, err := sectionOf(LLMMetadata, b).Metadata(); err == nil {
			t.Errorf("accepted malformed protobuf %x", b)
		}
	}
	b := graphFixture()
	for _, n := range []int{0, 7, 8, len(b) - 1} {
		if err := sectionOf(TFLiteModel, b[:n]).Tensors(func(Tensor) error { return nil }); err == nil {
			t.Errorf("accepted graph truncated to %d", n)
		}
	}
}

func TestExternalTensor(t *testing.T) {
	b := make(fixture, 8)
	copy(b[4:], "TFL3")
	root := b.table(0, 10)
	b[root[0]] = 3
	b.vec(root[4], 0, 4)
	group := b.table(b.vec(root[8], 1, 4), 1)
	b.text(group[0], "tflite_weights")
	ext := b.table(b.vec(root[9], 1, 4), 5)
	le.PutUint32(b[ext[0]:], 1<<31)
	b[ext[2]], b[ext[3]] = 32, 16
	b.text(ext[4], "unpacked")
	graph := b.table(b.vec(root[2], 1, 4), 5)
	b.text(graph[4], "prefill")
	pos := b.vec(graph[0], 2, 4)
	x := b.table(pos, 11)
	b.text(x[3], "qkv")
	b[x[1]] = 17
	le.PutUint32(b[x[10]:], 1<<31)
	shape := b.vec(x[0], 2, 4)
	b[shape], b[shape+4] = 1, 32
	q := b.table(x[4], 6)
	b.vec(q[2], 0, 4)
	b.vec(q[3], 0, 8)
	b[q[4]] = 2
	block := b.table(q[5], 3)
	b[block[0]], b[block[2]] = 1, 32
	le.PutUint32(b[block[1]:], 0xffffffff)
	scale := b.table(pos+4, 4)
	b.text(scale[3], "scale")
	b[scale[1]] = 1
	b.vec(scale[0], 0, 4)
	// The scale tensor uses an inline buffer.
	buffers := b.vec(root[4], 1, 4)
	buf := b.table(buffers, 1)
	b.vec(buf[0], 2, 1)
	walk := func() error {
		return sectionOf(TFLiteModel, b).Tensors(func(x Tensor) error {
			if x.Index == 0 && (x.Group != "tflite_weights" || x.Offset != 32 || x.Length != 16 || x.BlockSize != 32 || x.ScaleTensor != 1 || x.ZeroTensor != -1) {
				t.Fatal(x)
			}
			return nil
		})
	}
	if err := walk(); err != nil {
		t.Fatal(err)
	}
	b[block[0]] = 2
	if walk() == nil {
		t.Fatal("accepted out-of-range scale index")
	}
	b[block[0]] = 1
	b[ext[0]] = 1
	if walk() == nil {
		t.Fatal("accepted unresolved external buffer")
	}
}
