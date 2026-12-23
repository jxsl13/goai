//go:build darwin && cgo

package metal_test

import (
	"testing"

	"github.com/jxsl13/goai/backend/metal"
	"github.com/jxsl13/goai/internal/opfixture"
)

func TestResize2DParity(t *testing.T) {
	if !metal.Available() {
		t.Skip("requires Metal")
	}
	opfixture.CheckResize2D(t, metal.Backend{})
}
