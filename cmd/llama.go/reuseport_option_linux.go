//go:build linux && (386 || amd64 || arm)

package main

// Go's frozen syscall package omits SO_REUSEPORT on these Linux targets.
const reusePortOption = 0x0f
