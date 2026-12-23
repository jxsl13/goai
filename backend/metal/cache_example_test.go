//go:build darwin && cgo

package metal_test

import (
	"fmt"

	"github.com/jxsl13/goai/backend/metal"
)

func ExampleBackend_DecodeWeightCacheMemory() {
	used, limit := (metal.Backend{}).DecodeWeightCacheMemory()
	fmt.Println(used >= 0 && limit >= 0)
	// Output:
	// true
}
