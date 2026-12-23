//go:build !darwin || !cgo

package main

func metalDeviceName() string { return "" }
