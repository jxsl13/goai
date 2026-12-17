//go:build !darwin || !cgo

package main

func configureServingWeightCache(_ int64) func() { return func() {} }
