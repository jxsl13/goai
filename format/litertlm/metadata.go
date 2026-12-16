package litertlm

import (
	"encoding/binary"
	"errors"
	"io"
	"math"
	"unicode/utf8"
)

// Token holds either literal text or a sequence of token IDs.
type Token struct {
	Text string  // Literal token spelling.
	IDs  []int32 // Vocabulary indices.
}

// Metadata contains the common generation fields of LlmMetadata.
// Section.Reader exposes the original protobuf, including model-specific options.
type Metadata struct {
	Start, Pad        Token   // Beginning and padding tokens.
	Stop              []Token // Alternative end markers.
	MaxTokens         int32   // Maximum sequence length declared by the exporter.
	ModelType         uint32  // Field number of the LlmModelType oneof.
	Template          string  // Jinja prompt template.
	TopK              int32   // Sampler candidate limit.
	TopP, Temperature float32 // Sampler probability cutoff and temperature.
	MinRuntime        string  // Minimum LiteRT-LM runtime version.
}

var errProto = errors.New("litertlm: malformed LLM metadata")

// protoField is a wire value. The schema contains no protobuf groups.
type protoField struct {
	id, wire uint64
	num      uint64
	data     []byte
}

func fields(b []byte, visit func(protoField) error) error {
	for len(b) > 0 {
		tag, n := binary.Uvarint(b)
		if n <= 0 || tag < 8 || tag>>3 >= 1<<29 {
			return errProto
		}
		b = b[n:]
		v := protoField{id: tag >> 3, wire: tag & 7}
		switch v.wire {
		case 0, 2:
			v.num, n = binary.Uvarint(b)
			if n <= 0 {
				return errProto
			}
			b = b[n:]
			if v.wire == 2 {
				if v.num > uint64(len(b)) {
					return errProto
				}
				v.data, b = b[:v.num], b[v.num:]
			}
		case 1:
			if len(b) < 8 {
				return errProto
			}
			b = b[8:]
		case 5:
			if len(b) < 4 {
				return errProto
			}
			v.num = uint64(le.Uint32(b))
			b = b[4:]
		default:
			return errProto
		}
		if err := visit(v); err != nil {
			return err
		}
	}
	return nil
}

func token(b []byte) (Token, error) {
	var tok Token
	err := fields(b, func(v protoField) error {
		switch v.id {
		case 1:
			if v.wire != 2 {
				return errProto
			}
			tok = Token{}
			return fields(v.data, func(ids protoField) error {
				if ids.id != 1 {
					return nil
				}
				switch ids.wire {
				case 0:
					tok.IDs = append(tok.IDs, int32(ids.num))
				case 2:
					for len(ids.data) > 0 {
						x, n := binary.Uvarint(ids.data)
						if n <= 0 {
							return errProto
						}
						tok.IDs = append(tok.IDs, int32(x))
						ids.data = ids.data[n:]
					}
				default:
					return errProto
				}
				return nil
			})
		case 2:
			if v.wire != 2 || !utf8.Valid(v.data) {
				return errProto
			}
			tok = Token{Text: string(v.data)}
		}
		return nil
	})
	return tok, err
}

func (m *Metadata) sampler(v protoField) error {
	switch v.id {
	case 2:
		if v.wire != 0 {
			return errProto
		}
		m.TopK = int32(v.num)
	case 3, 4:
		if v.wire != 5 {
			return errProto
		}
		x := math.Float32frombits(uint32(v.num))
		if v.id == 3 {
			m.TopP = x
		} else {
			m.Temperature = x
		}
	}
	return nil
}

func (m *Metadata) field(v protoField) error {
	switch v.id {
	case 1, 2, 13:
		if v.wire != 2 {
			return errProto
		}
		t, err := token(v.data)
		if err != nil {
			return err
		}
		switch v.id {
		case 1:
			m.Start = t
		case 2:
			if len(m.Stop) >= 65536 {
				return errProto
			}
			m.Stop = append(m.Stop, t)
		case 13:
			m.Pad = t
		}
	case 4:
		if v.wire != 2 {
			return errProto
		}
		return fields(v.data, m.sampler)
	case 5:
		if v.wire != 0 {
			return errProto
		}
		m.MaxTokens = int32(v.num)
	case 6:
		if v.wire != 2 {
			return errProto
		}
		return fields(v.data, func(x protoField) error {
			if x.wire == 2 {
				m.ModelType = uint32(x.id)
			}
			return nil
		})
	case 7, 14:
		if v.wire != 2 || !utf8.Valid(v.data) {
			return errProto
		}
		if v.id == 7 {
			m.Template = string(v.data)
		} else {
			m.MinRuntime = string(v.data)
		}
	}
	return nil
}

// Metadata decodes an LLMMetadata section of at most 4 MiB.
func (s Section) Metadata() (Metadata, error) {
	if s.Kind != LLMMetadata || s.data == nil || s.data.Size() > 4<<20 {
		return Metadata{}, errors.New("litertlm: expected LLM metadata up to 4 MiB")
	}
	b, err := io.ReadAll(s.Reader())
	if err != nil {
		return Metadata{}, err
	}
	var m Metadata
	if err := fields(b, m.field); err != nil {
		return Metadata{}, err
	}
	return m, nil
}
