package serve

import (
	"net"
	"net/http"
	"net/netip"
	"strings"
)

// CORS configures cross-origin browser access the way llama-server's
// --cors-* options do. The zero value is not useful; start from
// DefaultCORSMethods and DefaultCORSHeaders.
type CORS struct {
	// Origins lists the origins allowed to read responses, each as sent in
	// the Origin header (scheme://host[:port]). The single entry "*" allows
	// every origin; the single entry "localhost" allows only same-origin
	// requests.
	Origins []string
	// Methods is sent as Access-Control-Allow-Methods on preflights.
	Methods string
	// Headers is sent as Access-Control-Allow-Headers on preflights.
	Headers string
	// Credentials allows credentialed requests. With Origins "*" the
	// request's own Origin is then echoed, because browsers refuse a "*"
	// together with credentials.
	Credentials bool
}

// llama-server's defaults for --cors-methods and --cors-headers.
const (
	DefaultCORSMethods = "GET, POST, DELETE, OPTIONS"
	DefaultCORSHeaders = "*"
)

func (c CORS) any() bool { return len(c.Origins) == 1 && c.Origins[0] == "*" }
func (c CORS) listed(o string) bool {
	// "localhost" has no scheme, so it matches no Origin: same origin only.
	if o == "" {
		return false
	}
	for _, allowed := range c.Origins {
		if strings.TrimSpace(allowed) == o {
			return true
		}
	}
	return false
}

// Handler wraps next with CORS headers, answers preflight OPTIONS requests
// without passing them on (they carry no credentials), and, unless Origins
// is "*", rejects with 403 the browser requests llama-server rejects:
// cross-origin requests from unlisted origins (CSRF), and requests that reach
// a loopback listener under a host name that is neither loopback nor an
// allowed origin's host (DNS rebinding). Clients that send no Origin and no
// cross-site Sec-Fetch-Site header, such as curl or SDKs, pass.
func (c CORS) Handler(next http.Handler) http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		origin := r.Header.Get("Origin")
		h := w.Header()
		switch {
		case c.any():
			if c.Credentials {
				if origin != "" {
					h.Set("Access-Control-Allow-Origin", origin)
				}
				h.Add("Vary", "Origin")
			} else {
				h.Set("Access-Control-Allow-Origin", "*")
			}
		case c.listed(origin):
			h.Set("Access-Control-Allow-Origin", origin)
			h.Add("Vary", "Origin")
		}
		// Browsers check Allow-Credentials on the actual response of a
		// credentialed request too, not only on the preflight.
		if c.Credentials && h.Get("Access-Control-Allow-Origin") != "" {
			h.Set("Access-Control-Allow-Credentials", "true")
		}
		if r.Method == http.MethodOptions {
			if !c.Credentials {
				h.Set("Access-Control-Allow-Credentials", "false")
			}
			h.Set("Access-Control-Allow-Methods", c.Methods)
			h.Set("Access-Control-Allow-Headers", c.Headers)
			w.WriteHeader(http.StatusOK)
			return
		}
		if !c.allows(r) {
			writeJSON(w, http.StatusForbidden, errorResponse{Error: apiError{
				Message: "Cross-origin request not allowed (see --cors-origins)",
				Type:    "permission_error", Code: "cross_origin_rejected",
			}})
			return
		}
		next.ServeHTTP(w, r)
	})
}

// allows is llama-server's request_origin_is_allowed. llama.go serves no web
// UI, so no path is a frontend path.
func (c CORS) allows(r *http.Request) bool {
	if c.any() {
		return true
	}
	if !c.hostAllowed(r) {
		return false
	}
	if origin := r.Header.Get("Origin"); origin != "" {
		if _, rest, ok := strings.Cut(origin, "://"); ok && r.Host != "" && strings.EqualFold(rest, r.Host) {
			return true // same origin
		}
		return c.listed(origin)
	}
	site := r.Header.Get("Sec-Fetch-Site")
	return site != "cross-site" && site != "same-site"
}

// hostAllowed is llama-server's DNS-rebinding guard: on a loopback listener
// the Host header must name loopback or the host of an allowed origin.
func (c CORS) hostAllowed(r *http.Request) bool {
	local, ok := r.Context().Value(http.LocalAddrContextKey).(net.Addr)
	if !ok || !loopback(addrHost(local.String())) {
		return true
	}
	name := strings.ToLower(hostName(r.Host))
	if name == "localhost" || name == "0.0.0.0" || name == "::" || loopback(name) {
		return true
	}
	for _, allowed := range c.Origins {
		if _, rest, ok := strings.Cut(strings.TrimSpace(allowed), "://"); ok && strings.EqualFold(rest, r.Host) {
			return true
		}
	}
	return false
}

// hostName strips the port and IPv6 brackets from a Host header value.
func hostName(host string) string {
	if strings.HasPrefix(host, "[") {
		end := strings.IndexByte(host, ']')
		if end < 0 {
			return ""
		}
		return host[1:end]
	}
	name, _, _ := strings.Cut(host, ":")
	return name
}

func addrHost(addr string) string {
	if host, _, err := net.SplitHostPort(addr); err == nil {
		return host
	}
	return addr
}

func loopback(host string) bool {
	ip, err := netip.ParseAddr(host)
	return err == nil && ip.Unmap().IsLoopback()
}
