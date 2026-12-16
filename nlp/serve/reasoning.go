package serve

import (
	"fmt"
	"strings"
)

// reasoningFormat validates a --reasoning-format or request value and
// reports whether thoughts are extracted. llama-server b13171 returns the
// same split for auto, deepseek and deepseek-legacy.
func reasoningFormat(format string) (extract bool, err error) {
	switch format {
	case "", "auto", "deepseek", "deepseek-legacy":
		return true, nil
	case "none":
		return false, nil
	default:
		return false, fmt.Errorf("unsupported reasoning_format %q (want none, auto, deepseek or deepseek-legacy)", format)
	}
}

const reasoningSpace = " \t\r\n"

// reasoningSplitter moves a leading thinking block of generated chat text
// into reasoning_content as llama-server does. The open tag and the
// whitespace after it are dropped, the reasoning ends before the close tag,
// and the content starts after the whitespace that follows it. Without a
// close tag all text is reasoning. Text that does not start with the open tag
// is content unless the prompt already opened the block. A prompt that ends
// inside a continued thought keeps the reply's leading whitespace.
type reasoningSplitter struct {
	open, close string
	state       int // splitUndecided, splitReasoning or splitContent
	skipSpace   bool
	pending     string
}

const (
	splitUndecided = iota
	splitReasoning
	splitContent
)

func newReasoningSplitter(tags *reasoningTags) *reasoningSplitter {
	s := &reasoningSplitter{open: tags.open, close: tags.close}
	switch {
	case tags.opened:
		s.state, s.skipSpace = splitReasoning, tags.atTag
	case tags.closed:
		// The prompt's block is over: unless the reply opens another one,
		// it is content after its leading whitespace.
		s.skipSpace = true
	}
	return s
}

// push adds generated text and returns what can be released. final flushes
// text held back as a possible tag prefix.
func (s *reasoningSplitter) push(piece string, final bool) (reasoning, content string) {
	s.pending += piece
	for {
		switch s.state {
		case splitUndecided:
			rest := strings.TrimLeft(s.pending, reasoningSpace)
			if s.skipSpace {
				s.pending = rest
			}
			if after, ok := strings.CutPrefix(rest, s.open); ok {
				s.pending, s.state, s.skipSpace = after, splitReasoning, true
				continue
			}
			if !final && strings.HasPrefix(s.open, rest) {
				return reasoning, content
			}
			s.state = splitContent
		case splitReasoning:
			if s.skipSpace {
				s.pending = strings.TrimLeft(s.pending, reasoningSpace)
				if s.pending == "" {
					return reasoning, content
				}
				s.skipSpace = false
			}
			if before, after, ok := strings.Cut(s.pending, s.close); ok {
				reasoning += before
				s.pending, s.state, s.skipSpace = after, splitContent, true
				continue
			}
			keep := 0
			if !final {
				keep = heldPrefix(s.pending, s.close)
			}
			reasoning += s.pending[:len(s.pending)-keep]
			s.pending = s.pending[len(s.pending)-keep:]
			return reasoning, content
		case splitContent:
			if s.skipSpace {
				s.pending = strings.TrimLeft(s.pending, reasoningSpace)
				if s.pending == "" {
					return reasoning, content
				}
				s.skipSpace = false
			}
			content += s.pending
			s.pending = ""
			return reasoning, content
		}
	}
}

// heldPrefix is the length of the longest suffix of text that starts tag.
func heldPrefix(text, tag string) int {
	for n := min(len(tag)-1, len(text)); n > 0; n-- {
		if strings.HasSuffix(text, tag[:n]) {
			return n
		}
	}
	return 0
}
