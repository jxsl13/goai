package main

import (
	"fmt"
	"time"

	"github.com/jxsl13/goai/internal/hwprobe"
	"github.com/jxsl13/goai/nlp/gpu"
)

// keepWarm lets the scheduler keep an idle model mapped on the GPU for limit
// after the last step, as long as that costs the user nothing noticeable: not
// on battery, in low power mode, or while the host is hot or short of memory.
func keepWarm(limit time.Duration, probe func() (hwprobe.Host, error)) func(time.Duration) bool {
	return func(idle time.Duration) bool {
		return idle <= limit && canSpendIdlePower(probe)
	}
}

func canSpendIdlePower(probe func() (hwprobe.Host, error)) bool {
	host, err := probe()
	return err == nil && !host.OnBattery && !host.LowPower && !host.MemoryPressure && host.Thermal < hwprobe.ThermalSerious
}

// prefillToolTurn evaluates the start of the next prompt while a tool runs.
// On battery the work could be wasted, for example when the client stops.
func prefillToolTurn(scheduler *gpu.BatchScheduler, log *serverLog) func(gpu.BatchRequest) {
	return func(req gpu.BatchRequest) {
		if !canSpendIdlePower(hwprobe.Probe) {
			return
		}
		if err := scheduler.Prefill(req); err != nil {
			fmt.Fprintf(log, "gollama: prefill during a tool call: %v\n", err)
		}
	}
}
