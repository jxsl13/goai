package gguf

import (
	"os"
	"syscall"
)

// disableFileCache keeps reads of f out of the page cache. It is only a hint,
// so a failure is ignored.
func disableFileCache(f *os.File) {
	conn, err := f.SyscallConn()
	if err != nil {
		return
	}
	_ = conn.Control(func(fd uintptr) {
		_, _, _ = syscall.Syscall(syscall.SYS_FCNTL, fd, syscall.F_NOCACHE, 1)
	})
}
