package serve

import "strings"

// promptHints is what the text of a prompt tells beyond its tokens.
type promptHints struct {
	shared int    // tokens up to the first message after the system prompt
	text   string // the prompt as rendered, empty when it came as tokens
}

// minNumberedLines is the shortest run of numbered lines taken for a file.
const minNumberedLines = 3

// unnumbered returns the tokens of the files that text shows with line
// numbers, without the numbers. A model that writes such a file back leaves
// them out.
func (s *server) unnumbered(text string) []int {
	plain := stripLineNumbers(text)
	if plain == "" {
		return nil
	}
	return s.cfg.Tokenizer.Encode(plain)
}

// stripLineNumbers collects every run of lines numbered n, n+1 and so on
// that is at least minNumberedLines long. It returns their contents.
func stripLineNumbers(text string) string {
	var out strings.Builder
	var run []string
	var next int
	var mark string
	flush := func() {
		if len(run) >= minNumberedLines {
			indent := mark == ":" || mark == "|"
			for _, line := range run {
				indent = indent && (line == "" || line[0] == ' ')
			}
			for _, line := range run {
				if indent && line != "" {
					line = line[1:]
				}
				out.WriteString(line)
				out.WriteByte('\n')
			}
		}
		run = run[:0]
	}
	for line := range strings.Lines(text) {
		number, sep, rest, ok := numberedLine(strings.TrimRight(line, "\r\n"))
		if !ok || len(run) > 0 && (number != next || sep != mark) {
			flush()
		}
		if ok {
			run = append(run, rest)
			next, mark = number+1, sep
		}
	}
	flush()
	return out.String()
}

// numberedLine splits "  12\tcode" as cat -n and most coding agents print it.
func numberedLine(line string) (number int, sep, rest string, ok bool) {
	i := 0
	for i < len(line) && line[i] == ' ' {
		i++
	}
	first := i
	for i < len(line) && i-first < 7 && line[i] >= '0' && line[i] <= '9' {
		number = 10*number + int(line[i]-'0')
		i++
	}
	if i == first {
		return 0, "", "", false
	}
	line = line[i:]
	for _, sep := range []string{"\t", "→", ":", "|", " |"} {
		if rest, ok := strings.CutPrefix(line, sep); ok {
			return number, strings.TrimLeft(sep, " "), rest, true
		}
	}
	return 0, "", "", false
}
