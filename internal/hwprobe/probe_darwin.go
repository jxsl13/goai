//go:build darwin && cgo

package hwprobe

/*
#cgo CFLAGS: -fobjc-arc -x objective-c
#cgo LDFLAGS: -framework Foundation -framework IOKit
#include "host_darwin.h"
*/
import "C"

import (
	"fmt"
	"math"
	"unsafe"

	"github.com/jxsl13/goai/backend/metal"
)

// Probe samples the active Metal device and native macOS host counters.
func Probe() (Host, error) {
	budget, allocated, id, ok := metal.MemoryBudget()
	name := metal.DeviceName()
	if !ok || name == "" {
		return Host{}, fmt.Errorf("hwprobe: Metal device or working-set limit unavailable")
	}
	var sample C.goai_host_snapshot
	switch code := C.goai_read_host(C.uint64_t(id), &sample); code {
	case 0:
	case 1:
		return Host{}, fmt.Errorf("hwprobe: hw.memsize unavailable")
	case 2:
		return Host{}, fmt.Errorf("hwprobe: macOS product version unavailable")
	case 3:
		return Host{}, fmt.Errorf("hwprobe: host VM statistics unavailable")
	default:
		return Host{}, fmt.Errorf("hwprobe: native host probe failed (%d)", int(code))
	}
	if uint64(sample.physical) > math.MaxInt64 || uint64(sample.available) > math.MaxInt64 ||
		sample.thermal < 0 || int(sample.thermal) > int(ThermalCritical) {
		return Host{}, fmt.Errorf("hwprobe: native host probe returned out-of-range values")
	}
	return Host{
		GPUName: name, GPUCores: int(sample.cores), GPUUtilization: int(sample.utilization),
		MetalBudget: budget, MetalAllocated: allocated, PhysicalRAM: int64(sample.physical),
		HostAvailable: int64(sample.available), Thermal: ThermalState(sample.thermal),
		LowPower: sample.lowPower != 0, OnBattery: sample.onBattery != 0,
		OSVersion: C.GoString(&sample.osVersion[0]),
	}, nil
}

func decodeRegistryFixture(data []byte) (cores, utilization int, ok bool) {
	var coreCount, busy C.int
	valid := C.goai_read_registry_fixture(unsafe.Pointer(unsafe.SliceData(data)), C.size_t(len(data)), &coreCount, &busy)
	return int(coreCount), int(busy), valid != 0
}
