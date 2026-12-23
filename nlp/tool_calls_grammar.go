package nlp

import (
	"fmt"
	"strconv"
	"strings"
)

// ToolCallGrammar returns a GBNF grammar for one or more complete tool calls
// from the selected family. Pass it to [NewGrammarGuide] when the generation
// must consist of tool calls. The grammar constrains the wire format, while
// tool names and parameter requirements are defined by the caller's tools.
func ToolCallGrammar(family string) (string, error) {
	syntax, err := toolSyntax(family)
	if err != nil {
		return "", err
	}
	if syntax.json {
		return jsonToolGrammar + jsonPrimitives, nil
	}
	if syntax.gemma {
		return gemmaToolGrammar + toolOpaqueGrammar(gemmaToolQuote) + jsonPrimitives, nil
	}
	return qwenToolGrammar + toolOpaqueGrammar("</parameter>"), nil
}

const qwenToolGrammar = `root ::= ws (tool-call ws)+
tool-call ::= "<tool_call>" ws "<function=" tag-name ">" ws (parameter ws)* "</function>" ws "</tool_call>"
parameter ::= "<parameter=" tag-name ">" opaque "</parameter>"
tag-name ::= [^\x00-\x1f<>]+
ws ::= [ \t\r\n]*
`

const jsonToolGrammar = `root ::= ws (tool-call ws)+
tool-call ::= "<tool_call>" ws "{" sp "\"name\"" sp ":" sp json-string sp "," sp "\"arguments\"" sp ":" sp json-object sp "}" ws "</tool_call>"
ws ::= [ \t\r\n]*
`

const gemmaToolGrammar = `root ::= ws (tool-call ws)+
tool-call ::= "<|tool_call>" ws "call:" function-name "{" ws members? "}" ws "<tool_call|>"
function-name ::= [a-zA-Z0-9._-]+
members ::= member ("," ws member)*
member ::= (bare-key | quoted) ws ":" ws argument ws
bare-key ::= [^\x00-\x20<>{},:\[\]]+
argument ::= quoted | "{" ws members? "}" | "[" ws (argument ws ("," ws argument ws)*)? "]" | json-number | "true" | "false" | "null"
quoted ::= "<|\"|>" opaque "<|\"|>"
ws ::= [ \t\r\n]*
`

// toolOpaqueGrammar matches arbitrary text up to a delimiter that starts
// with '<' and contains no other '<'. A partial delimiter can end a chunk;
// a mismatching byte starts an ordinary run up to the next '<'.
func toolOpaqueGrammar(delimiter string) string {
	var b strings.Builder
	b.WriteString(`opaque ::= [^<]* ("<" opaque-1)*`)
	b.WriteByte('\n')
	for i := 1; i < len(delimiter); i++ {
		fmt.Fprintf(&b, `opaque-%d ::= "" | [^<%c] [^<]*`, i, delimiter[i])
		if i+1 < len(delimiter) {
			fmt.Fprintf(&b, ` | %s opaque-%d`, strconv.Quote(delimiter[i:i+1]), i+1)
		}
		b.WriteByte('\n')
	}
	return b.String()
}
