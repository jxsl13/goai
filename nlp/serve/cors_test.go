package serve

import (
	"context"
	"net"
	"net/http"
	"net/http/httptest"
	"testing"
)

func TestCORS(t *testing.T) {
	ok := http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) { w.WriteHeader(http.StatusNoContent) })
	loop := &net.TCPAddr{IP: net.IPv4(127, 0, 0, 1), Port: 8080}
	lan := &net.TCPAddr{IP: net.IPv4(192, 168, 1, 5), Port: 8080}
	list := CORS{Origins: []string{"https://app.example", " http://tool.test:3000"}, Methods: DefaultCORSMethods, Headers: DefaultCORSHeaders}
	same := CORS{Origins: []string{"localhost"}, Methods: DefaultCORSMethods, Headers: DefaultCORSHeaders}
	anyCreds := CORS{Origins: []string{"*"}, Methods: DefaultCORSMethods, Headers: DefaultCORSHeaders, Credentials: true}
	anyPlain := anyCreds
	anyPlain.Credentials = false
	for _, tc := range []struct {
		name    string
		cors    CORS
		method  string
		local   net.Addr
		host    string
		headers map[string]string
		status  int
		acao    string
	}{
		{"any with credentials echoes", anyCreds, "POST", loop, "localhost:8080", map[string]string{"Origin": "https://evil.example"}, 204, "https://evil.example"},
		{"any without credentials", anyPlain, "POST", loop, "localhost:8080", map[string]string{"Origin": "https://evil.example"}, 204, "*"},
		{"listed origin", list, "POST", loop, "localhost:8080", map[string]string{"Origin": "https://app.example"}, 204, "https://app.example"},
		{"listed origin with stripped spaces", list, "POST", loop, "localhost:8080", map[string]string{"Origin": "http://tool.test:3000"}, 204, "http://tool.test:3000"},
		{"unlisted origin rejected", list, "POST", loop, "localhost:8080", map[string]string{"Origin": "https://evil.example"}, 403, ""},
		{"same origin through LAN address", same, "POST", lan, "192.168.1.5:8080", map[string]string{"Origin": "http://192.168.1.5:8080"}, 204, ""},
		{"localhost rejects other local ports", same, "POST", loop, "localhost:8080", map[string]string{"Origin": "http://localhost:5173"}, 403, ""},
		{"curl without origin", same, "POST", loop, "127.0.0.1:8080", nil, 204, ""},
		{"cross-site no-cors request rejected", list, "POST", loop, "localhost:8080", map[string]string{"Sec-Fetch-Site": "cross-site"}, 403, ""},
		{"DNS rebinding rejected", list, "POST", loop, "attacker.example:8080", nil, 403, ""},
		{"loopback reached by allowed origin's host", list, "POST", loop, "app.example", nil, 204, ""},
		{"LAN listener skips the host guard", list, "POST", lan, "anything.example", nil, 204, ""},
		{"IPv6 loopback host", same, "POST", &net.TCPAddr{IP: net.IPv6loopback}, "[::1]:8080", nil, 204, ""},
		{"preflight answered without the handler", list, "OPTIONS", loop, "localhost:8080", map[string]string{"Origin": "https://app.example"}, 200, "https://app.example"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			r := httptest.NewRequest(tc.method, "/v1/chat/completions", nil)
			r.Host = tc.host
			for k, v := range tc.headers {
				r.Header.Set(k, v)
			}
			r = r.WithContext(context.WithValue(r.Context(), http.LocalAddrContextKey, tc.local))
			w := httptest.NewRecorder()
			tc.cors.Handler(ok).ServeHTTP(w, r)
			if w.Code != tc.status || w.Header().Get("Access-Control-Allow-Origin") != tc.acao {
				t.Fatalf("status %d, ACAO %q; want %d, %q: %s", w.Code, w.Header().Get("Access-Control-Allow-Origin"), tc.status, tc.acao, w.Body)
			}
			if tc.method == "OPTIONS" {
				h := w.Header()
				if h.Get("Access-Control-Allow-Methods") != DefaultCORSMethods || h.Get("Access-Control-Allow-Headers") != "*" ||
					h.Get("Access-Control-Allow-Credentials") != "false" {
					t.Fatalf("preflight headers %v", h)
				}
			}
		})
	}
}

// TestCORSCredentialsOnActualResponses checks that a credentialed fetch from
// an allowed origin gets Allow-Credentials on the response itself.
func TestCORSCredentialsOnActualResponses(t *testing.T) {
	ok := http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) { w.WriteHeader(http.StatusNoContent) })
	for _, tc := range []struct {
		name   string
		cors   CORS
		origin string
		want   string
	}{
		{"listed with credentials", CORS{Origins: []string{"https://app.example"}, Credentials: true}, "https://app.example", "true"},
		{"any with credentials", CORS{Origins: []string{"*"}, Credentials: true}, "https://x.example", "true"},
		{"without credentials", CORS{Origins: []string{"https://app.example"}}, "https://app.example", ""},
		{"no origin, nothing allowed", CORS{Origins: []string{"*"}, Credentials: true}, "", ""},
	} {
		r := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", nil)
		if tc.origin != "" {
			r.Header.Set("Origin", tc.origin)
		}
		w := httptest.NewRecorder()
		tc.cors.Handler(ok).ServeHTTP(w, r)
		if got := w.Header().Get("Access-Control-Allow-Credentials"); got != tc.want || w.Code != http.StatusNoContent {
			t.Errorf("%s: status %d, Allow-Credentials %q, want %q", tc.name, w.Code, got, tc.want)
		}
	}
}
