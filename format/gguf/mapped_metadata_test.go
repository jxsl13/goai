package gguf

import (
	"bytes"
	"encoding/binary"
	"io"
	"reflect"
	"strconv"
	"strings"
	"testing"
)

func TestMappedMetadataOwnsStringArrays(t *testing.T) {
	words := make([]any, 4097)
	for i := range words {
		words[i] = "token-" + strconv.Itoa(i)
	}
	words[0], words[127], words[len(words)-1] = "", strings.Repeat("x", 80<<10), "\x00\xff"
	meta := map[string]any{"nested": []any{words}, "tail": "after array"}
	var buf bytes.Buffer
	if err := Write(&buf, &File{Version: 3, Metadata: meta}); err != nil {
		t.Fatal(err)
	}
	file, err := parseMapped(buf.Bytes())
	if err != nil {
		t.Fatal(err)
	}
	// ReadFile unmaps immediately and OpenRaw callers can retain the metadata
	// after Close. Reusing the input catches strings still backed by the mapping.
	clear(buf.Bytes())
	if !reflect.DeepEqual(file.meta, meta) {
		t.Fatal("metadata changed when the input was overwritten")
	}
}

func TestMappedArrayMatchesStream(t *testing.T) {
	for _, v := range []any{true, int8(-1), uint8(255), int16(-2), uint16(65535), int32(-3),
		uint32(123456), int64(-4), uint64(1 << 60), float32(0.25), float64(-3.5), "token"} {
		arr := make([]any, 1025)
		for i := range arr {
			arr[i] = v
		}
		var buf bytes.Buffer
		w := writer{w: &buf}
		if err := w.body(vtArray, arr); err != nil {
			t.Fatal(err)
		}
		data := buf.Bytes()
		for _, end := range []int{0, 7, 12, 13, len(data) - 1, len(data)} {
			plain := reader{r: bytes.NewReader(data[:end])}
			mapped := reader{mapped: data[:end]}
			want, wantErr := plain.value(vtArray)
			got, gotErr := mapped.value(vtArray)
			if gotErr != wantErr || !reflect.DeepEqual(got, want) {
				t.Fatalf("type %T, prefix %d: mapped err %v, stream err %v, values equal %v",
					v, end, gotErr, wantErr, reflect.DeepEqual(got, want))
			}
		}
	}
}

func TestMappedStringArrayLimits(t *testing.T) {
	data := binary.LittleEndian.AppendUint32(nil, vtString)
	data = binary.LittleEndian.AppendUint64(data, 1<<24)
	rd := reader{mapped: data}
	if _, err := rd.value(vtArray); err != io.EOF {
		t.Fatalf("empty array payload: got %v, want EOF", err)
	}
	rd = reader{mapped: binary.LittleEndian.AppendUint64(data, maxMetadataString+1)}
	if _, err := rd.value(vtArray); err == nil {
		t.Fatal("accepted oversized string")
	}
	rd = reader{mapped: binary.LittleEndian.AppendUint64(data, 0)}
	if _, err := rd.valueDepth(vtArray, 64); err == nil || !strings.Contains(err.Error(), "nesting") {
		t.Fatalf("deeply nested array: got %v", err)
	}
}
