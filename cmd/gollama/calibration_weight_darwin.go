//go:build darwin && cgo

package main

import "github.com/jxsl13/goai/backend/metal"

func configureServingWeightCache(bytes int64) func() {
	if bytes == 0 {
		return func() {}
	}
	_, budget := (metal.Backend{}).DecodeWeightCacheMemory()
	metal.SetWeightCacheGB(float64(bytes) / 1e9)
	return func() { metal.SetWeightCacheGB(float64(budget) / 1e9) }
}
