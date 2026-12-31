//go:build blas && cgo && (darwin || linux)

package nn_test

import (
	"testing"

	"github.com/jxsl13/goai/backend"
	_ "github.com/jxsl13/goai/backend/blas"
)

func BenchmarkBLASPreference(b *testing.B) {
	be, _ := backend.Get(backend.BLAS)
	benchPreferenceLogProbs(b, be, 0)
}

func BenchmarkBLASGKD(b *testing.B) {
	be, _ := backend.Get(backend.BLAS)
	benchGKDTraining(b, be)
}

func TestBLASPreferenceFusion(t *testing.T) {
	be, ok := backend.Get(backend.BLAS)
	if !ok {
		t.Fatal("missing BLAS backend")
	}
	t.Run("dense", func(t *testing.T) { checkTokenFusion(t, be, 0) })
	t.Run("padded", func(t *testing.T) { checkTokenFusion(t, be, 7) })
	t.Run("distillation", func(t *testing.T) { checkGKDFusion(t, be) })
}
