package main

import (
	"io"
	"net"
	"runtime"
	"strings"
	"testing"
)

func TestReusePortSettings(t *testing.T) {
	env := func(key string) (string, bool) { return "1", key == "LLAMA_ARG_REUSE_PORT" }
	cfg, err := parseSettings([]string{"-m", "fixture.gguf"}, io.Discard, env)
	if err != nil || !cfg.reusePort {
		t.Fatalf("environment: reusePort=%v, err=%v", cfg.reusePort, err)
	}
	cfg, err = parseSettings([]string{"--reuse-port=false"}, io.Discard, env)
	if err != nil || cfg.reusePort {
		t.Fatalf("override: reusePort=%v, err=%v", cfg.reusePort, err)
	}
	_, err = parseSettings([]string{"--host", "llama.sock", "--reuse-port"}, io.Discard, noEnvironment)
	if err == nil || !strings.Contains(err.Error(), "--reuse-port requires a TCP listener") {
		t.Fatalf("Unix socket: %v", err)
	}
}

func TestReusePortListeners(t *testing.T) {
	switch runtime.GOOS {
	case "darwin", "linux", "freebsd", "openbsd", "netbsd", "dragonfly":
	default:
		t.Skip("requires SO_REUSEPORT")
	}
	for _, reuse := range []bool{false, true} {
		args := []string{"--host", "127.0.0.1", "--port", "0"}
		if reuse {
			args = append(args, "--reuse-port")
		}
		cfg, err := parseSettings(args, io.Discard, noEnvironment)
		if err != nil {
			t.Fatal(err)
		}
		first, err := cfg.listen(t.Context())
		if err != nil {
			t.Fatal(err)
		}
		defer first.Close()
		cfg.port = first.Addr().(*net.TCPAddr).Port
		second, err := cfg.listen(t.Context())
		if !reuse {
			if err == nil {
				second.Close()
				t.Fatal("port sharing enabled by default")
			}
			continue
		}
		if err != nil {
			t.Fatal(err)
		}
		defer second.Close()
		if err := first.Close(); err != nil {
			t.Fatal(err)
		}
		var d net.Dialer
		conn, err := d.DialContext(t.Context(), "tcp", second.Addr().String())
		if err != nil {
			t.Fatalf("connect after first listener closed: %v", err)
		}
		conn.Close()
	}
}
