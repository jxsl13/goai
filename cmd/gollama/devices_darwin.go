//go:build darwin && cgo

package main

import "github.com/jxsl13/goai/backend/metal"

func metalDeviceName() string { return metal.DeviceName() }
