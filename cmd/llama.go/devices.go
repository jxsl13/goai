package main

import (
	"fmt"
	"io"

	"github.com/jxsl13/goai/backend"
)

const metalDeviceID = "MTL0"

func listOffloadDevices(out io.Writer) {
	fmt.Fprintln(out, "Available devices:")
	b, ok := backend.Get(backend.Metal)
	if !ok {
		return
	}
	name := metalDeviceName()
	if name == "" {
		name = "Metal"
	}
	fmt.Fprintf(out, "  %s (%s)", metalDeviceID, name)
	if memory, ok := b.(backend.MemoryProber); ok {
		if bytes, ok := memory.AvailableMemory(); ok {
			fmt.Fprintf(out, " (%d MiB available)", bytes>>20)
		}
	}
	fmt.Fprintln(out)
}
