//go:build darwin || linux

// Package cputime reads process CPU time, including native inference threads.
package cputime

import "syscall"

// Read returns user and system CPU time in nanoseconds.
func Read() (user, system int64, err error) {
	var u syscall.Rusage
	err = syscall.Getrusage(syscall.RUSAGE_SELF, &u)
	return u.Utime.Nano(), u.Stime.Nano(), err
}
