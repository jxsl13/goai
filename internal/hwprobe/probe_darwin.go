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
	"syscall"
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
	if uint64(sample.physical) > math.MaxInt64 || sample.thermal < 0 || int(sample.thermal) > int(ThermalCritical) {
		return Host{}, fmt.Errorf("hwprobe: native host probe returned out-of-range values")
	}
	available, ok := reclaimableBytes(uint64(sample.physical), vmPages{
		pageSize: uint64(sample.pageSize), free: uint64(sample.freePages), inactive: uint64(sample.inactivePages),
		purgeable: uint64(sample.purgeablePages), speculative: uint64(sample.speculativePages),
		wired: uint64(sample.wiredPages), compressor: uint64(sample.compressorPages),
		anonymous: uint64(sample.anonymousPages), fileBacked: uint64(sample.fileBackedPages),
	})
	if !ok {
		return Host{}, fmt.Errorf("hwprobe: native host probe returned out-of-range values")
	}
	// 1 is normal, 2 a warning and 4 critical.
	pressure, err := syscall.SysctlUint32("kern.memorystatus_vm_pressure_level")
	return Host{
		MemoryPressure: err == nil && pressure > 1,

		GPUName: name, GPUCores: int(sample.cores), GPUUtilization: int(sample.utilization),
		MetalBudget: budget, MetalAllocated: allocated, PhysicalRAM: int64(sample.physical),
		HostAvailable: available, Thermal: ThermalState(sample.thermal),
		LowPower: sample.lowPower != 0, OnBattery: sample.onBattery != 0,
		OSVersion: C.GoString(&sample.osVersion[0]),
	}, nil
}

func decodeRegistryFixture(data []byte) (cores, utilization int, ok bool) {
	var coreCount, busy C.int
	valid := C.goai_read_registry_fixture(unsafe.Pointer(unsafe.SliceData(data)), C.size_t(len(data)), &coreCount, &busy)
	return int(coreCount), int(busy), valid != 0
}
