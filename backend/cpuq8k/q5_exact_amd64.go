//go:build cgo && (darwin || linux)

package cpuq8k

import "github.com/jxsl13/goai/backend"

func (provider) uploadExactQ5([]byte, int, int) (backend.ResidentWeight, error) {
	return nil, backend.ErrQuantUnsupported
}
