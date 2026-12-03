//go:build blas && cgo && (darwin || linux)

package goai_test

import (
	"testing"

	_ "github.com/jxsl13/goai"
	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/tensor"
)

func TestNativeBLASRegistration(t *testing.T) {
	b, ok := backend.Get(backend.BLAS)
	if !ok {
		t.Fatal("importing goai failed to register the tagged native BLAS backend")
	}
	if _, ok := b.Kernel(backend.OpMatMul, tensor.F64); !ok {
		t.Fatal("registered native BLAS backend lacks float64 matmul")
	}
}
