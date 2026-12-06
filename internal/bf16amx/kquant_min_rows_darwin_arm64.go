//go:build goexperiment.simd && !amxhalf

package bf16amx

// MinKQuantRows is the smallest prompt sent to the AMX K-quant dispatcher.
const MinKQuantRows = 32
