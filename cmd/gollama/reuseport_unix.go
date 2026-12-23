//go:build darwin || linux || freebsd || openbsd || netbsd || dragonfly

package main

import (
	"os"
	"syscall"
)

func enablePortReuse(_, _ string, conn syscall.RawConn) error {
	var sockErr error
	if err := conn.Control(func(fd uintptr) {
		sockErr = syscall.SetsockoptInt(int(fd), syscall.SOL_SOCKET, reusePortOption, 1)
	}); err != nil {
		return err
	}
	if sockErr != nil {
		return os.NewSyscallError("setsockopt SO_REUSEPORT", sockErr)
	}
	return nil
}
