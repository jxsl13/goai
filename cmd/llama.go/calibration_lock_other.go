//go:build !darwin && !linux

package main

import "sync"

// Serialize in-process updates on platforms without the directory lock.
var calibrationMu sync.Mutex

func lockCalibration(string) (func(), error) {
	calibrationMu.Lock()
	return calibrationMu.Unlock, nil
}
