package nlp

import (
	"strconv"
	"strings"
)

// Gemma 4 splits only at newline boundaries. A vocabulary entry for an
// entire newline run takes precedence over merging individual newlines.
func (t *BPETokenizer) encodeGemma4(text string) []int {
	text = strings.ReplaceAll(text, " ", spaceMeta)
	var out []int
	var scratch ggufMergeScratch
	for len(text) > 0 {
		end := strings.IndexByte(text, '\n')
		if end < 0 {
			end = len(text)
		}
		if end == 0 {
			for end < len(text) && text[end] == '\n' {
				end++
			}
			run := text[:end]
			if id, ok := t.vocab[run]; ok && !t.specials.blocked(run) {
				out = append(out, id)
				text = text[end:]
				continue
			}
		}
		out = t.bpeInto(text[:end], out, &scratch)
		text = text[end:]
	}
	return out
}

func (t *BPETokenizer) appendGemma4Bytes(out []int, piece string) []int {
	const hex = "0123456789ABCDEF"
	for i := 0; i < len(piece); i++ {
		b := piece[i]
		name := [...]byte{'<', '0', 'x', hex[b>>4], hex[b&15], '>'}
		if id, ok := t.vocab[string(name[:])]; ok {
			out = append(out, id)
		} else if t.hasUnk {
			out = append(out, t.unkID)
		}
	}
	return out
}

func (t *BPETokenizer) decodeGemma4(ids []int) string {
	var out strings.Builder
	out.Grow(len(ids) * 4)
	for _, id := range ids {
		if marker, ok := t.specials.textForID(id); ok {
			out.WriteString(marker)
			continue
		}
		if uint(id) >= uint(len(t.decoder)) {
			continue
		}
		piece := t.decoder[id]
		if len(piece) == 6 && strings.HasPrefix(piece, "<0x") && piece[5] == '>' {
			if b, err := strconv.ParseUint(piece[3:5], 16, 8); err == nil {
				out.WriteByte(byte(b))
				continue
			}
		}
		writeUnescapedMeta(&out, piece)
	}
	return out.String()
}
