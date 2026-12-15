package main

import (
	"crypto/tls"
	"fmt"
)

// tlsConfig loads --ssl-key-file and --ssl-cert-file. It returns nil when
// neither is set, so llama.go serves plain HTTP as before.
func (cfg settings) tlsConfig() (*tls.Config, error) {
	if cfg.sslKeyFile == "" && cfg.sslCertFile == "" {
		return nil, nil
	}
	pair, err := tls.LoadX509KeyPair(cfg.sslCertFile, cfg.sslKeyFile)
	if err != nil {
		return nil, fmt.Errorf("llama.go: load TLS key pair: %w", err)
	}
	return &tls.Config{Certificates: []tls.Certificate{pair}, MinVersion: tls.VersionTLS12}, nil
}
