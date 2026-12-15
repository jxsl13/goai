package serve_test

import (
	"fmt"
	"net/http"
	"net/http/httptest"

	"github.com/jxsl13/goai/nlp/serve"
)

// ExampleCORS lets one web app read replies and answers its preflight
// before any authentication; other origins get 403.
func ExampleCORS() {
	cors := serve.CORS{
		Origins: []string{"https://app.example"},
		Methods: serve.DefaultCORSMethods,
		Headers: serve.DefaultCORSHeaders,
	}
	api := http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) { fmt.Fprint(w, "ok") })
	h := cors.Handler(api)
	for _, r := range []struct{ method, origin string }{
		{http.MethodOptions, "https://app.example"},
		{http.MethodPost, "https://app.example"},
		{http.MethodPost, "https://evil.example"},
	} {
		req := httptest.NewRequest(r.method, "/v1/chat/completions", nil)
		req.Header.Set("Origin", r.origin)
		w := httptest.NewRecorder()
		h.ServeHTTP(w, req)
		fmt.Println(r.method, r.origin, w.Code, w.Header().Get("Access-Control-Allow-Origin"))
	}
	// Output:
	// OPTIONS https://app.example 200 https://app.example
	// POST https://app.example 200 https://app.example
	// POST https://evil.example 403
}
