// Package hwprobe samples the hardware and operating conditions used by inference calibration.
package hwprobe

// ThermalState is the host's thermal pressure.
type ThermalState uint8

const (
	ThermalNominal ThermalState = iota
	ThermalFair
	ThermalSerious
	ThermalCritical
)

// Host describes the inference device, memory budgets and current operating conditions.
type Host struct {
	GPUName        string
	GPUCores       int // zero when the driver does not report a core count
	MetalBudget    int64
	MetalAllocated int64
	PhysicalRAM    int64
	HostAvailable  int64 // bytes the OS can hand out without paging out application memory, including the file cache
	GPUUtilization int   // percentage, or -1 when the driver does not report it
	Thermal        ThermalState
	LowPower       bool
	OnBattery      bool
	MemoryPressure bool // the kernel asks processes to free memory
	OSVersion      string
}
