//go:build darwin || (linux && !386 && !amd64 && !arm) || freebsd || openbsd || netbsd || dragonfly

package main

import "syscall"

const reusePortOption = syscall.SO_REUSEPORT
