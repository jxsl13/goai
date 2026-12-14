//go:build darwin && cgo

package metal_test

import (
	"testing"

	"github.com/jxsl13/goai/backend/metal"
	"github.com/jxsl13/goai/internal/opfixture"
	"github.com/jxsl13/goai/tensor"
)

func TestReflectPad2DParity(t *testing.T) {
	if !metal.Available() {
		t.Skip("requires Metal")
	}
	opfixture.CheckReflectPad2D(t, metal.Backend{}, tensor.F32)
}
