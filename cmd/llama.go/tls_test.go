package main

import (
	"crypto/ecdsa"
	"crypto/elliptic"
	"crypto/rand"
	"crypto/tls"
	"crypto/x509"
	"crypto/x509/pkix"
	"encoding/pem"
	"io"
	"math/big"
	"net"
	"net/http"
	"os"
	"path/filepath"
	"testing"
	"time"
)

// writeTestCertificate writes a self-signed certificate for 127.0.0.1.
func writeTestCertificate(t *testing.T) (keyFile, certFile string, pool *x509.CertPool) {
	t.Helper()
	key, err := ecdsa.GenerateKey(elliptic.P256(), rand.Reader)
	if err != nil {
		t.Fatal(err)
	}
	tmpl := &x509.Certificate{
		SerialNumber: big.NewInt(1), Subject: pkix.Name{CommonName: "llama.go test"},
		NotBefore: time.Now().Add(-time.Hour), NotAfter: time.Now().Add(time.Hour),
		IPAddresses: []net.IP{net.IPv4(127, 0, 0, 1)}, KeyUsage: x509.KeyUsageDigitalSignature,
		ExtKeyUsage: []x509.ExtKeyUsage{x509.ExtKeyUsageServerAuth},
	}
	der, err := x509.CreateCertificate(rand.Reader, tmpl, tmpl, &key.PublicKey, key)
	if err != nil {
		t.Fatal(err)
	}
	keyDER, err := x509.MarshalECPrivateKey(key)
	if err != nil {
		t.Fatal(err)
	}
	dir := t.TempDir()
	keyFile, certFile = filepath.Join(dir, "key.pem"), filepath.Join(dir, "cert.pem")
	if err := os.WriteFile(keyFile, pem.EncodeToMemory(&pem.Block{Type: "EC PRIVATE KEY", Bytes: keyDER}), 0o600); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(certFile, pem.EncodeToMemory(&pem.Block{Type: "CERTIFICATE", Bytes: der}), 0o644); err != nil {
		t.Fatal(err)
	}
	cert, err := x509.ParseCertificate(der)
	if err != nil {
		t.Fatal(err)
	}
	pool = x509.NewCertPool()
	pool.AddCert(cert)
	return keyFile, certFile, pool
}

func TestTLSFlags(t *testing.T) {
	keyFile, certFile, pool := writeTestCertificate(t)
	env := map[string]string{"LLAMA_ARG_SSL_KEY_FILE": keyFile, "LLAMA_ARG_SSL_CERT_FILE": certFile}
	cfg, err := parseSettings([]string{"-m", "fixture.gguf"}, io.Discard, func(name string) (string, bool) { v, ok := env[name]; return v, ok })
	if err != nil {
		t.Fatal(err)
	}
	config, err := cfg.tlsConfig()
	if err != nil || config == nil {
		t.Fatalf("tlsConfig: %v, %v", config, err)
	}
	cfg.port = 0
	listener, err := cfg.listen(t.Context())
	if err != nil {
		t.Fatal(err)
	}
	srv := &http.Server{Handler: http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) { io.WriteString(w, "ok") })}
	go srv.Serve(tls.NewListener(listener, config))
	defer srv.Close()
	client := &http.Client{Transport: &http.Transport{TLSClientConfig: &tls.Config{RootCAs: pool}}}
	resp, err := client.Get("https://" + listener.Addr().String() + "/")
	if err != nil {
		t.Fatal(err)
	}
	body, _ := io.ReadAll(resp.Body)
	resp.Body.Close()
	if string(body) != "ok" || resp.TLS == nil {
		t.Fatalf("HTTPS reply %q, TLS state %v", body, resp.TLS)
	}

	plain, err := parseSettings([]string{"-m", "fixture.gguf"}, io.Discard, noEnvironment)
	if err != nil {
		t.Fatal(err)
	}
	if config, err := plain.tlsConfig(); config != nil || err != nil {
		t.Fatalf("no TLS flags: %v, %v", config, err)
	}
	for _, args := range [][]string{{"--ssl-key-file", keyFile}, {"--ssl-cert-file", certFile}} {
		if _, err := parseSettings(append([]string{"-m", "fixture.gguf"}, args...), io.Discard, noEnvironment); err == nil {
			t.Errorf("%v alone was accepted", args)
		}
	}
	swapped, err := parseSettings([]string{"-m", "fixture.gguf", "--ssl-key-file", certFile, "--ssl-cert-file", keyFile}, io.Discard, noEnvironment)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := swapped.tlsConfig(); err == nil {
		t.Error("swapped key and certificate were accepted")
	}
}
