package main

import (
	"bufio"
	"errors"
	"fmt"
	"io"
	"net"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"
)

// startTimed serves handler with the timeouts that gollama sets.
func startTimed(t *testing.T, handler http.Handler, timeout time.Duration) *httptest.Server {
	t.Helper()
	srv := httptest.NewUnstartedServer(limitStalls(handler, timeout))
	srv.Config.ReadTimeout, srv.Config.WriteTimeout = timeout, timeout
	srv.Start()
	t.Cleanup(srv.Close)
	return srv
}

func TestTimeoutAllowsLongResponses(t *testing.T) {
	const timeout = 200 * time.Millisecond
	srv := startTimed(t, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if _, err := io.Copy(io.Discard, r.Body); err != nil {
			t.Error(err)
		}
		// Wait for the first token, then stream for longer than the timeout.
		select {
		case <-time.After(3 * timeout):
		case <-r.Context().Done():
			t.Errorf("%s: the waiting request was canceled", r.Method)
			return
		}
		for i := range 5 {
			fmt.Fprintln(w, i)
			if err := http.NewResponseController(w).Flush(); err != nil {
				t.Error(err)
			}
			time.Sleep(timeout / 2)
		}
	}), timeout)
	for _, request := range []struct{ method, body string }{{"GET", ""}, {"POST", "prompt"}} {
		// Two requests share a connection.
		for range 2 {
			req, err := http.NewRequest(request.method, srv.URL, strings.NewReader(request.body))
			if err != nil {
				t.Fatal(err)
			}
			resp, err := srv.Client().Do(req)
			if err != nil {
				t.Fatal(err)
			}
			body, err := io.ReadAll(resp.Body)
			resp.Body.Close()
			if err != nil || string(body) != "0\n1\n2\n3\n4\n" {
				t.Fatalf("%s: got %q, %v", request.method, body, err)
			}
		}
	}
}

func TestTimeoutAllowsSlowUploads(t *testing.T) {
	const timeout = 200 * time.Millisecond
	srv := startTimed(t, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if _, err := io.Copy(w, r.Body); err != nil {
			t.Error(err)
		}
	}), timeout)
	body, upload := io.Pipe()
	go func() {
		for range 5 {
			time.Sleep(timeout / 2)
			fmt.Fprint(upload, "x")
		}
		upload.Close()
	}()
	resp, err := srv.Client().Post(srv.URL, "text/plain", body)
	if err != nil {
		t.Fatal(err)
	}
	defer resp.Body.Close()
	if got, err := io.ReadAll(resp.Body); err != nil || string(got) != "xxxxx" {
		t.Fatalf("got %q, %v", got, err)
	}
}

func TestTimeoutEndsStalledRequests(t *testing.T) {
	const timeout = 100 * time.Millisecond
	result := make(chan error, 1)
	srv := startTimed(t, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		_, err := io.Copy(io.Discard, r.Body)
		for err == nil && r.URL.Path == "/write" {
			_, err = w.Write(make([]byte, 1<<16))
		}
		result <- err
	}), timeout)
	for path, length := range map[string]int{"/read": 10, "/write": 0} {
		t.Run(path, func(t *testing.T) {
			conn, err := net.Dial("tcp", srv.Listener.Addr().String())
			if err != nil {
				t.Fatal(err)
			}
			defer conn.Close()
			fmt.Fprintf(conn, "POST %s HTTP/1.1\r\nHost: x\r\nContent-Length: %d\r\n\r\n", path, length)
			select {
			case err := <-result:
				if netErr, ok := errors.AsType[net.Error](err); !ok || !netErr.Timeout() {
					t.Fatalf("got %v, want a timeout", err)
				}
			case <-time.After(10 * time.Second):
				t.Fatal("the stalled request did not end")
			}
		})
	}
}

func TestTimeoutKeepsDisconnects(t *testing.T) {
	started, canceled := make(chan struct{}), make(chan struct{})
	srv := startTimed(t, http.HandlerFunc(func(_ http.ResponseWriter, r *http.Request) {
		_, _ = io.Copy(io.Discard, r.Body)
		close(started)
		<-r.Context().Done()
		close(canceled)
	}), time.Hour)
	conn, err := net.Dial("tcp", srv.Listener.Addr().String())
	if err != nil {
		t.Fatal(err)
	}
	w := bufio.NewWriter(conn)
	fmt.Fprint(w, "POST / HTTP/1.1\r\nHost: x\r\nContent-Length: 2\r\n\r\nhi")
	w.Flush()
	<-started
	conn.Close()
	select {
	case <-canceled:
	case <-time.After(10 * time.Second):
		t.Fatal("a disconnect did not cancel the request")
	}
}
