package litertlm

import (
	"encoding/binary"
	"errors"
	"io"
	"unicode/utf8"
)

var le = binary.LittleEndian
var errFlat = errors.New("litertlm: malformed or oversized FlatBuffer")

// Only follow the fixed-depth paths used by the two schemas. Offsets are
// relative to the containing FlatBuffer, never to the enclosing bundle.
type flat struct {
	r       io.ReaderAt
	size    int64
	windows [16]window
	next    int
	read    int64
	budget  int64
	err     error
}

func (f *flat) take(n int64) bool {
	if f.err != nil || n < 0 || n > f.budget {
		if f.err == nil {
			f.err = errFlat
		}
		return false
	}
	f.budget -= n
	return true
}

type window struct {
	start int64
	data  []byte
}

// Tensor descriptors, shared vtables and buffer locations are often far
// apart. Keep a few pages in rotation, with a bound on total I/O even
// for adversarial offsets. A view is valid only until the next read.
func (f *flat) bytes(pos, n int64) []byte {
	if f.err != nil {
		return nil
	}
	if pos < 0 || n < 0 || n > 1<<20 || pos > f.size-n {
		f.err = errFlat
		return nil
	}
	for i := range f.windows {
		w := &f.windows[i]
		if j := pos - w.start; j >= 0 && j <= int64(len(w.data))-n {
			return w.data[j : j+n]
		}
		if w.data == nil {
			break
		}
	}
	const page = 16 << 10
	start := pos / page * page
	length := min(f.size-start, max(page, pos-start+n))
	f.read += length
	if f.read > 256<<20 {
		f.err = errFlat
		return nil
	}
	w := &f.windows[f.next]
	f.next = (f.next + 1) % len(f.windows)
	if cap(w.data) < int(length) {
		w.data = make([]byte, length)
	}
	w.data = w.data[:length]
	w.start = start
	if _, err := f.r.ReadAt(w.data, start); err != nil {
		f.err = err
		return nil
	}
	return w.data[pos-start : pos-start+n]
}

func (f *flat) number(pos, width int64) uint64 {
	b := f.bytes(pos, width)
	switch len(b) {
	case 1:
		return uint64(b[0])
	case 2:
		return uint64(le.Uint16(b))
	case 4:
		return uint64(le.Uint32(b))
	case 8:
		return le.Uint64(b)
	}
	return 0
}

type table struct {
	f                     *flat
	pos, vt, fields, size int64
}

func (f *flat) indirect(pos int64) int64 {
	off := int64(f.number(pos, 4))
	if off < 4 || off > f.size-pos {
		f.err = errFlat
		return 0
	}
	return pos + off
}

func (f *flat) tableAt(pos int64) table {
	if !f.take(32) {
		return table{f: f}
	}
	p := f.indirect(pos)
	// Deduplicated vtables can be on either side of the object.
	v := p - int64(int32(f.number(p, 4)))
	n, size := int64(f.number(v, 2)), int64(f.number(v+2, 2))
	if n < 4 || n%2 != 0 || v > f.size-n || size < 4 || p > f.size-size {
		f.err = errFlat
	}
	return table{f, p, v, (n - 4) / 2, size}
}

func (t table) field(i, width int64) int64 {
	if i >= t.fields {
		return 0
	}
	off := int64(t.f.number(t.vt+4+2*i, 2))
	if off == 0 {
		return 0
	}
	if off < 4 || off > t.size-width {
		t.f.err = errFlat
		return 0
	}
	return t.pos + off
}

func (t table) num(i, width int64) uint64 {
	if p := t.field(i, width); p != 0 {
		return t.f.number(p, width)
	}
	return 0
}

func (t table) child(i int64) table {
	if p := t.field(i, 4); p != 0 {
		return t.f.tableAt(p)
	}
	return table{f: t.f}
}

func (t table) vector(i, width int64) (int64, int) {
	p := t.field(i, 4)
	if p == 0 {
		return 0, 0
	}
	v := t.f.indirect(p)
	n := int64(t.f.number(v, 4))
	if n > (t.f.size-v-4)/width || !t.f.take(n*width) {
		t.f.err = errFlat
		return 0, 0
	}
	return v + 4, int(n)
}

func (t table) text(i int64) string {
	p, n := t.vector(i, 1)
	if p == 0 {
		return ""
	}
	b := t.f.bytes(p, int64(n)+1)
	if len(b) == 0 || b[n] != 0 || !utf8.Valid(b[:n]) {
		t.f.err = errFlat
		return ""
	}
	return string(b[:n])
}

func (t table) each(i int64, visit func(int, table) error) error {
	pos, n := t.vector(i, 4)
	for j := range n {
		item := t.f.tableAt(pos + 4*int64(j))
		if t.f.err != nil {
			return t.f.err
		}
		if err := visit(j, item); err != nil {
			return err
		}
	}
	return t.f.err
}
