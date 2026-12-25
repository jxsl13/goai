package main

import (
	"bufio"
	"crypto/sha256"
	"crypto/subtle"
	"encoding/csv"
	"fmt"
	"net/http"
	"os"
	"strings"
)

// apiKeys uses fixed-size digests so authentication compares every configured
// key independently of its length or its position in the list.
type apiKeys [][sha256.Size]byte

func loadAPIKeys(lists, paths []string) (apiKeys, error) {
	var keys apiKeys
	configured := false
	for _, list := range lists {
		if list == "" {
			continue
		}
		configured = true
		if strings.ContainsAny(list, "\r\n") {
			return nil, fmt.Errorf("gollama: --api-key must be one comma-separated list")
		}
		fields, err := csv.NewReader(strings.NewReader(list)).Read()
		if err != nil {
			return nil, fmt.Errorf("gollama: invalid --api-key list: %w", err)
		}
		for _, field := range fields {
			if field != "" {
				keys = append(keys, sha256.Sum256([]byte(field)))
			}
		}
	}
	for _, path := range paths {
		configured = true
		var err error
		keys, err = keys.readFile(path)
		if err != nil {
			return nil, err
		}
	}
	if configured && len(keys) == 0 {
		return nil, fmt.Errorf("gollama: API key configuration contains no keys")
	}
	return keys, nil
}

func (keys apiKeys) readFile(path string) (apiKeys, error) {
	file, err := os.Open(path)
	if err != nil {
		return nil, fmt.Errorf("gollama: open API key file: %w", err)
	}
	defer file.Close()
	scanner := bufio.NewScanner(file)
	for scanner.Scan() {
		key := scanner.Bytes()
		if len(key) != 0 && key[0] != '#' {
			keys = append(keys, sha256.Sum256(key))
		}
	}
	if err := scanner.Err(); err != nil {
		return nil, fmt.Errorf("gollama: read API key file %q: %w", path, err)
	}
	return keys, nil
}

func (keys apiKeys) accepts(authorization string) bool {
	scheme, token, _ := strings.Cut(authorization, " ")
	return strings.EqualFold(scheme, "Bearer") && keys.contains(token)
}

// contains reports whether token is a key. Anthropic clients send it alone in
// the X-Api-Key header.
func (keys apiKeys) contains(token string) bool {
	if token == "" {
		return false
	}
	digest := sha256.Sum256([]byte(token))
	var match int
	for i := range keys {
		match |= subtle.ConstantTimeCompare(digest[:], keys[i][:])
	}
	return match == 1
}

func (cfg settings) wrapHandler(handler http.Handler) http.Handler {
	if len(cfg.keys) != 0 {
		next := handler
		handler = http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			if r.URL.Path != "/health" && r.URL.Path != "/v1/health" && !cfg.keys.accepts(r.Header.Get("Authorization")) && !cfg.keys.contains(r.Header.Get("X-Api-Key")) {
				w.Header().Set("WWW-Authenticate", "Bearer")
				http.Error(w, "Unauthorized", http.StatusUnauthorized)
				return
			}
			next.ServeHTTP(w, r)
		})
	}
	if cfg.apiPrefix != "" {
		handler = http.StripPrefix(cfg.apiPrefix, handler)
	}
	if cfg.cors != nil {
		// Outermost: preflights carry no Authorization header.
		handler = cfg.cors.Handler(handler)
	}
	return handler
}
