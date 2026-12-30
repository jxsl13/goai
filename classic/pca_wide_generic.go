//go:build !arm64 || purego

package classic

import "github.com/jxsl13/goai/backend"

func (*PCA) tryShortWide(_ backend.Backend, _ [][]float64, _, _, _ int) (bool, error) {
	return false, nil
}
