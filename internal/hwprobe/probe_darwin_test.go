//go:build darwin && cgo

package hwprobe

import (
	"fmt"
	"strings"
	"testing"
	"time"

	"github.com/jxsl13/goai/backend/metal"
)

func TestRegistryStatistics(t *testing.T) {
	for _, tc := range []struct {
		name, xml          string
		cores, utilization int
	}{
		{"busy", "<key>gpu-core-count</key><integer>19</integer><key>PerformanceStatistics</key><dict><key>Device Utilization %</key><integer>97</integer></dict>", 19, 97},
		{"idle", "<key>PerformanceStatistics</key><dict><key>Device Utilization %</key><integer>0</integer></dict>", 0, 0},
		{"unknown", "<key>PerformanceStatistics</key><dict/>", 0, -1},
		{"invalid", "<key>gpu-core-count</key><real>19.5</real><key>PerformanceStatistics</key><dict><key>Device Utilization %</key><integer>101</integer></dict>", 0, -1},
		{"wrong-types", "<key>gpu-core-count</key><true/><key>PerformanceStatistics</key><array/>", 0, -1},
	} {
		t.Run(tc.name, func(t *testing.T) {
			data := []byte(fmt.Sprintf(`<?xml version="1.0" encoding="UTF-8"?><plist version="1.0"><dict>%s</dict></plist>`, tc.xml))
			cores, utilization, ok := decodeRegistryFixture(data)
			if !ok || cores != tc.cores || utilization != tc.utilization {
				t.Fatalf("registry: got %d cores and %d%% (%t), want %d cores and %d%%", cores, utilization, ok, tc.cores, tc.utilization)
			}
		})
	}
	if _, _, valid := decodeRegistryFixture([]byte("not a plist")); valid {
		t.Fatal("accepted invalid IORegistry data")
	}
}

func TestProbeHost(t *testing.T) {
	if !metal.Available() {
		t.Skip("Metal unavailable")
	}
	start := time.Now()
	first, err := Probe()
	if err != nil {
		t.Fatal(err)
	}
	firstLatency := time.Since(start)
	time.Sleep(100 * time.Millisecond)
	start = time.Now()
	second, err := Probe()
	if err != nil {
		t.Fatal(err)
	}
	secondLatency := time.Since(start)
	for _, h := range []Host{first, second} {
		if h.GPUName == "" || h.MetalBudget <= 0 || h.MetalAllocated < 0 || h.PhysicalRAM <= 0 ||
			h.HostAvailable <= 0 || h.OSVersion == "" || h.GPUUtilization < -1 ||
			h.GPUUtilization > 100 || h.Thermal > ThermalCritical {
			t.Fatalf("invalid host sample %+v", h)
		}
		if strings.HasPrefix(h.GPUName, "Apple M2") && (h.GPUCores == 0 || h.GPUUtilization < 0) {
			t.Fatalf("incomplete Apple M2 GPU telemetry %+v", h)
		}
	}
	if first.GPUName != second.GPUName || first.GPUCores != second.GPUCores ||
		first.MetalBudget != second.MetalBudget || first.PhysicalRAM != second.PhysicalRAM ||
		first.OSVersion != second.OSVersion {
		t.Fatalf("static properties changed: first %+v, second %+v", first, second)
	}
	t.Logf("first %+v (%s), second %+v (%s)", first, firstLatency, second, secondLatency)
}
