//go:build !darwin && !linux && !freebsd && !openbsd && !netbsd && !dragonfly

package main

import (
	"errors"
	"syscall"
)

func enablePortReuse(_, _ string, _ syscall.RawConn) error {
	return errors.New("gollama: --reuse-port is unavailable on this platform")
}
