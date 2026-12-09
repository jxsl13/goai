package gguf

import (
	"bufio"
	"bytes"
	"encoding/binary"
	"errors"
	"io"
	"reflect"
	"strings"
	"testing"
	"testing/iotest"
)

func TestStreamMetadataOwnsStrings(t *testing.T) {
	words := make([]any, 1026)
	for i := range words {
		words[i] = "vocabulary"
	}
	words[0], words[511], words[512], words[1025] = "", strings.Repeat("a", 64<<10), strings.Repeat("b", (64<<10)+1), "\xff\x00"
	var wire bytes.Buffer
	const marker = "next record"
	if err := (&writer{w: &wire}).body(vtArray, words); err != nil {
		t.Fatal(err)
	}
	wire.WriteString(marker)
	for _, fragmented := range []bool{false, true} {
		data := bytes.Clone(wire.Bytes())
		br := bufio.NewReaderSize(bytes.NewReader(data), 128<<10)
		var source io.Reader = br
		if fragmented {
			source = iotest.HalfReader(bytes.NewReader(data))
		}
		rd := reader{r: source}
		got, err := rd.value(vtArray)
		if err != nil {
			t.Fatal(err)
		}
		tail, err := io.ReadAll(source)
		if err != nil || string(tail) != marker {
			t.Fatalf("unconsumed bytes %q, err %v", tail, err)
		}
		if !fragmented {
			// Refill the caller's buffer to catch strings that alias Peek's bytes.
			br.Reset(bytes.NewReader(make([]byte, br.Size())))
			if _, err := br.Peek(br.Size()); err != nil {
				t.Fatal(err)
			}
		}
		clear(data)
		if !reflect.DeepEqual(got, words) {
			t.Fatal("decoded tokens differ after releasing the input")
		}
	}
}

func TestStreamMetadataErrorBoundaries(t *testing.T) {
	// Large arrays take the streaming path. Whole scalar boundaries preserve EOF,
	// and a short scalar or string body preserves ErrUnexpectedEOF.
	data := func(et uint32, body []byte) []byte {
		b := binary.LittleEndian.AppendUint32(nil, et)
		b = binary.LittleEndian.AppendUint64(b, 1<<24)
		return append(b, body...)
	}
	for _, test := range []struct {
		name string
		wire []byte
		want error
	}{
		{"no scalar", data(vtU64, nil), io.EOF},
		{"one block", data(vtU64, make([]byte, 8192)), io.EOF},
		{"partial scalar", data(vtU64, make([]byte, 8193)), io.ErrUnexpectedEOF},
		{"empty string body", data(vtString, binary.LittleEndian.AppendUint64(nil, 1<<24)), io.EOF},
		{"short long string", data(vtString, append(binary.LittleEndian.AppendUint64(nil, 1<<24), make([]byte, 8192)...)), io.ErrUnexpectedEOF},
	} {
		t.Run(test.name, func(t *testing.T) {
			rd := reader{r: iotest.HalfReader(bytes.NewReader(test.wire))}
			if got, err := rd.value(vtArray); got != nil || err != test.want {
				t.Fatalf("got %v, %v; want nil, %v", got, err, test.want)
			}
		})
	}
	stop := errors.New("source stopped")
	rd := reader{r: io.MultiReader(bytes.NewReader(data(vtI32, []byte{1, 2, 3})), iotest.ErrReader(stop))}
	if _, err := rd.value(vtArray); err != stop {
		t.Fatalf("source error %v, want %v", err, stop)
	}
	// A buffered fast path must stop exactly after the invalid prefix, even when
	// later bytes already occupy the caller's buffer.
	wire := data(vtString, binary.LittleEndian.AppendUint64(nil, ^uint64(0)))
	wire = append(wire, "unread"...)
	br := bufio.NewReaderSize(bytes.NewReader(wire), 128)
	rd = reader{r: br}
	if _, err := rd.value(vtArray); err == nil || !strings.Contains(err.Error(), "unreasonable string length") {
		t.Fatalf("invalid length error: %v", err)
	}
	tail, err := io.ReadAll(br)
	if err != nil || string(tail) != "unread" {
		t.Fatalf("unconsumed bytes %q, err %v", tail, err)
	}
}
