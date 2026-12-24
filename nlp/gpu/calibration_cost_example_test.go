package gpu

import (
	"fmt"
	"time"
)

func ExampleDecodeTiming() {
	timing := DecodeTiming{Streams: 4, KVTokens: 2048, Step: 54 * time.Millisecond}
	fmt.Println(timing.KVTokens/timing.Streams, timing.Step)
	// Output:
	// 512 54ms
}

func ExamplePromptTiming() {
	probe := PromptTiming{Rows: 256, Prefill: 800 * time.Millisecond}
	fmt.Println(float64(probe.Rows)/probe.Prefill.Seconds(), "tokens/s")
	// Output:
	// 320 tokens/s
}

func ExampleWeightCacheTiming() {
	cache := WeightCacheTiming{Bytes: 64 << 20, Uncached: 950 * time.Millisecond, Cached: 800 * time.Millisecond}
	fmt.Println(cache.Uncached-cache.Cached, "saved")
	// Output:
	// 150ms saved
}

func ExampleSpeculationTiming() {
	timing := SpeculationTiming{Ordinary: 60 * time.Millisecond, Adaptive: 20 * time.Millisecond, MatchesOutput: true}
	if timing.MatchesOutput {
		fmt.Println(timing.Ordinary.Seconds() / timing.Adaptive.Seconds())
	}
	// Output:
	// 3
}

func ExampleCalibration() {
	cal := Calibration{Decode: []DecodeTiming{
		{Streams: 1, KVTokens: 512, Step: 32 * time.Millisecond},
		{Streams: 2, KVTokens: 1024, Step: 52 * time.Millisecond},
	}}
	cost := FitDecodeCost(cal.Decode, float64(40*time.Millisecond), 0)
	fmt.Println(cost.StepTime(2, 1024))
	// Output:
	// 52ms
}

func ExampleDecodeCost() {
	cost := FitDecodeCost(nil, float64(30*time.Millisecond), 1000)
	fmt.Println(cost.Measured(), cost.StepTime(8, 32000))
	// Output:
	// false 62ms
}

func ExampleWithMetalBatchWeightCache() {
	var settings metalBatchConfig
	WithMetalBatchWeightCache(true)(&settings)
	fmt.Println(settings.cacheWeights(4))
	// Output:
	// true
}

func ExampleWithMetalCPUExperts() {
	var cfg metalBatchConfig
	WithMetalCPUExperts([]int{0, 3})(&cfg)
	fmt.Println(cfg.cpuExperts[0], cfg.cpuExperts[1])
	// Output: true false
}

func ExampleWithMetalCPUPrefill() {
	var cfg metalBatchConfig
	WithMetalCPUPrefill()(&cfg)
	fmt.Println(cfg.cpuPrefill)
	// Output: true
}

func ExampleWithQwen35CPUExperts() {
	var cfg qwen35MetalConfig
	WithQwen35CPUExperts([]int{1, 3})(&cfg)
	fmt.Println(cfg.pool.cpuExperts[3])
	// Output: true
}
