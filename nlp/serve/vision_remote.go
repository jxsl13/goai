package serve

import (
	"context"
	"errors"
	"fmt"
	"io"
	"net"
	"net/http"
	"net/netip"
	"syscall"
	"time"
)

// maxRemoteImageBytes bounds a downloaded image, as llama-server's 10 MB.
const maxRemoteImageBytes = 10 << 20

// RemoteImageClient returns the client llama-server uses for http(s) image
// URLs: ten seconds per image, at most five redirects, no proxy and, unless
// allowPrivate, connections to public addresses only. The address check runs
// on every connection, redirects included, after the name is resolved, so a
// name cannot point at a loopback, private, link-local (cloud metadata) or
// other internal address.
func RemoteImageClient(allowPrivate bool) *http.Client {
	dialer := &net.Dialer{Timeout: 10 * time.Second}
	if !allowPrivate {
		dialer.Control = func(_, address string, _ syscall.RawConn) error {
			host, _, err := net.SplitHostPort(address)
			if err != nil {
				return err
			}
			addr, err := netip.ParseAddr(host)
			if err != nil || !publicAddr(addr) {
				return fmt.Errorf("host is not a public address: %s", host)
			}
			return nil
		}
	}
	return &http.Client{
		Timeout: 10 * time.Second,
		Transport: &http.Transport{
			DialContext:           dialer.DialContext,
			TLSHandshakeTimeout:   10 * time.Second,
			ResponseHeaderTimeout: 10 * time.Second,
			MaxIdleConns:          4,
			IdleConnTimeout:       30 * time.Second,
		},
		CheckRedirect: func(req *http.Request, via []*http.Request) error {
			// via holds the requests made so far; follow five redirects.
			if len(via) > 5 {
				return errors.New("too many redirects")
			}
			if req.URL.Scheme != "http" && req.URL.Scheme != "https" {
				return fmt.Errorf("redirect to %s is not allowed", req.URL.Scheme)
			}
			return nil
		},
	}
}

// publicAddr is llama-server's server_addr_is_public.
func publicAddr(addr netip.Addr) bool {
	addr = addr.Unmap()
	if addr.Is6() {
		b := addr.As16()
		if [12]byte(b[:12]) == [12]byte{0, 0x64, 0xff, 0x9b} { // NAT64 64:ff9b::/96
			return publicAddr(netip.AddrFrom4([4]byte(b[12:])))
		}
		return [12]byte(b[:12]) != [12]byte{} && // ::/96: unspecified, loopback, IPv4-compatible
			b[0]&0xfe != 0xfc && // fc00::/7 unique local
			!(b[0] == 0xfe && b[1]&0x80 == 0x80) && // fe80::/10 link-local, fec0::/10 site-local
			b[0] != 0xff && // multicast
			addr.Zone() == ""
	}
	b := addr.As4()
	return !(b[0] == 0 || b[0] == 10 || b[0] == 127 || b[0] >= 224 || // this network, private, loopback, multicast, reserved
		b[0] == 100 && b[1]&0xc0 == 64 || // 100.64.0.0/10 CGNAT
		b[0] == 169 && b[1] == 254 || // link-local, cloud metadata
		b[0] == 172 && b[1]&0xf0 == 16 || // 172.16.0.0/12
		b[0] == 192 && b[1] == 168 || // 192.168.0.0/16
		b[0] == 192 && b[1] == 0 && b[2] == 0 || // 192.0.0.0/24
		b[0] == 198 && b[1]&0xfe == 18) // 198.18.0.0/15
}

// fetchImage downloads an http(s) image URL with Vision.Remote. The
// download ends when ctx, the chat request's, does.
func (v *Vision) fetchImage(ctx context.Context, url string) ([]byte, error) {
	if v.Remote == nil {
		return nil, fmt.Errorf("http(s) image URLs are not enabled on this server")
	}
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, url, nil)
	if err != nil {
		return nil, fmt.Errorf("failed to download image: %w", err)
	}
	resp, err := v.Remote.Do(req)
	if err != nil {
		return nil, fmt.Errorf("failed to download image: %w", err)
	}
	defer resp.Body.Close()
	if resp.StatusCode < 200 || resp.StatusCode >= 300 {
		return nil, fmt.Errorf("failed to download image: HTTP %d", resp.StatusCode)
	}
	data, err := io.ReadAll(io.LimitReader(resp.Body, maxRemoteImageBytes+1))
	if err != nil {
		return nil, fmt.Errorf("failed to download image: %w", err)
	}
	if len(data) > maxRemoteImageBytes {
		return nil, fmt.Errorf("failed to download image: more than %d bytes", maxRemoteImageBytes)
	}
	return data, nil
}
