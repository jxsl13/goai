package main

import (
	"time"

	"github.com/jxsl13/goai/internal/hwprobe"
)

// keepWarm lets the scheduler keep an idle model mapped on the GPU for limit
// after the last step, as long as that costs the user nothing noticeable: not
// on battery, in low power mode, or while the host is hot or short of memory.
func keepWarm(limit time.Duration, probe func() (hwprobe.Host, error)) func(time.Duration) bool {
	return func(idle time.Duration) bool {
		if idle > limit {
			return false
		}
		host, err := probe()
		return err == nil && !host.OnBattery && !host.LowPower && !host.MemoryPressure && host.Thermal < hwprobe.ThermalSerious
	}
}
