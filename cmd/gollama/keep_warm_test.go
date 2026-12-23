package main

import (
	"errors"
	"testing"
	"time"

	"github.com/jxsl13/goai/internal/hwprobe"
)

func TestKeepWarmStops(t *testing.T) {
	for _, tc := range []struct {
		name string
		host hwprobe.Host
		err  error
		idle time.Duration
		want bool
	}{
		{name: "plugged in", idle: time.Minute, want: true},
		{name: "warm host", host: hwprobe.Host{Thermal: hwprobe.ThermalFair}, want: true},
		{name: "limit", idle: 301 * time.Second},
		{name: "battery", host: hwprobe.Host{OnBattery: true}},
		{name: "low power", host: hwprobe.Host{LowPower: true}},
		{name: "memory pressure", host: hwprobe.Host{MemoryPressure: true}},
		{name: "hot host", host: hwprobe.Host{Thermal: hwprobe.ThermalSerious}},
		{name: "failed probe", err: errors.New("probe")},
	} {
		keep := keepWarm(300*time.Second, func() (hwprobe.Host, error) { return tc.host, tc.err })
		if got := keep(tc.idle); got != tc.want {
			t.Errorf("%s: keep warm %t, want %t", tc.name, got, tc.want)
		}
	}
}
