//go:build darwin && cgo

package metal_test

import (
	"testing"

	"github.com/jxsl13/goai/backend/metal"
	"github.com/jxsl13/goai/internal/opfixture"
	"github.com/jxsl13/goai/tensor"
)

func TestConvTranspose2DParity(t *testing.T) {
	if !metal.Available() {
		t.Skip("requires Metal")
	}
	opfixture.CheckConvTranspose2D(t, metal.Backend{}, tensor.F32, 2e-5)
}
