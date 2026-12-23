//go:build darwin && cgo

package metal

// int mtl_paged_kv_memory_pressure(void);
import "C"

// PagedKVMemoryPressure reports whether macOS has warned of memory pressure.
// Existing KV storage remains usable while a warning is active.
func (Backend) PagedKVMemoryPressure() bool {
	return C.mtl_paged_kv_memory_pressure() != 0
}
