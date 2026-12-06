//go:build q8k && cgo && (arm64 || amd64) && (darwin || linux) && (!arm64 || !q8ki8mm)

package cpuq8k

import "github.com/jxsl13/goai/tensor"

// SupportsResidentQuantGroupRows reports support for packed batch groups.
func (groupedProvider) SupportsResidentQuantGroupRows(int) bool { return false }

func (groupedProvider) tryI8MMGroup(*tensor.Tensor, [3]*weight, int) ([3]*tensor.Tensor, bool, error) {
	return [3]*tensor.Tensor{}, false, nil
}
