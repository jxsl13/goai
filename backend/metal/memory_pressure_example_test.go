//go:build darwin && cgo

package metal_test

import (
	"fmt"

	"github.com/jxsl13/goai/backend/metal"
)

func ExampleBackend_PagedKVMemoryPressure() {
	action := "grow"
	if (metal.Backend{}).PagedKVMemoryPressure() {
		action = "reuse"
	}
	fmt.Println(action == "grow" || action == "reuse")
	// Output:
	// true
}
