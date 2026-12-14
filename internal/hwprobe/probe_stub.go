//go:build !darwin || !cgo

package hwprobe

import "errors"

// Probe is unavailable without native macOS support.
func Probe() (Host, error) {
	return Host{}, errors.New("hwprobe: Metal host probing requires macOS and cgo")
}
