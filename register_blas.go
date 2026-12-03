//go:build blas

package goai

// Register the optional host matrix backend when its native library is available.
import _ "github.com/jxsl13/goai/backend/blas"
