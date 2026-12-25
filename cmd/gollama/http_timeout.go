package main

import (
	"io"
	"net/http"
	"time"
)

// limitStalls restarts the connection's read and write deadlines at each
// operation, as llama-server's HTTP library does. The deadlines of http.Server
// cover the whole request instead and cut a stream that still generates.
func limitStalls(next http.Handler, timeout time.Duration) http.Handler {
	if timeout <= 0 {
		return next
	}
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		control := http.NewResponseController(w)
		if r.Body != nil && r.Body != http.NoBody {
			r = r.WithContext(r.Context())
			r.Body = &timedBody{ReadCloser: r.Body, control: control, timeout: timeout}
		}
		next.ServeHTTP(&timedWriter{ResponseWriter: w, control: control, timeout: timeout}, r)
	})
}

type timedBody struct {
	io.ReadCloser
	control *http.ResponseController
	timeout time.Duration
}

func (b *timedBody) Read(p []byte) (int, error) {
	_ = b.control.SetReadDeadline(time.Now().Add(b.timeout))
	return b.ReadCloser.Read(p)
}

type timedWriter struct {
	http.ResponseWriter
	control *http.ResponseController
	timeout time.Duration
}

// Unwrap lets http.ResponseController reach the connection.
func (w *timedWriter) Unwrap() http.ResponseWriter { return w.ResponseWriter }

func (w *timedWriter) renew() { _ = w.control.SetWriteDeadline(time.Now().Add(w.timeout)) }

func (w *timedWriter) WriteHeader(code int) {
	w.renew()
	w.ResponseWriter.WriteHeader(code)
}

func (w *timedWriter) Write(p []byte) (int, error) {
	w.renew()
	return w.ResponseWriter.Write(p)
}

// FlushError implements the flush of http.ResponseController.
func (w *timedWriter) FlushError() error {
	w.renew()
	return w.control.Flush()
}
