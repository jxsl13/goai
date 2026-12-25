package serve

import (
	"encoding/json"
	"fmt"
	"net/http"
)

// replyFormat writes one chat reply in the format of an API other than
// OpenAI's chat completions. A value serves a single request.
type replyFormat interface {
	// delta streams the next part of the message. The first call starts the
	// stream.
	delta(w http.ResponseWriter, head replyHead, m message) error
	// end completes a stream, which may have had no delta.
	end(w http.ResponseWriter, head replyHead, result replyResult) error
	// fail ends a stream after an error.
	fail(w http.ResponseWriter, message string)
	// whole writes a reply that is not streamed.
	whole(w http.ResponseWriter, head replyHead, result replyResult)
}

// replyHead is what is known about a reply before it is complete.
type replyHead struct {
	created int64
	serial  uint64
	model   string
	// usage counts the tokens after the given number of output tokens. The
	// count of cached prompt tokens is final once the first token arrived.
	usage func(output int) *usage
}

type replyResult struct {
	message message
	finish  string // "stop", "length" or "tool_calls"
	stop    string // the stop string that ended the reply
	usage   *usage
}

// sendNamedEvent sends an event whose data repeats its name as "type".
func sendNamedEvent(w http.ResponseWriter, name string, fields map[string]any) error {
	fields["type"] = name
	data, err := json.Marshal(fields)
	if err != nil {
		return err
	}
	if _, err := fmt.Fprintf(w, "event: %s\ndata: %s\n\n", name, data); err != nil {
		return err
	}
	return http.NewResponseController(w).Flush()
}
