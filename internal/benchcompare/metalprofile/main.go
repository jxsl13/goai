//go:build darwin && cgo

// Command metalprofile compares ordinary and timestamped batched Metal
// decode steps at the same token histories. It emits JSON on stdout.
package main

import (
	"context"
	"crypto/sha256"
	"encoding/binary"
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"math"
	"os"
	"runtime/trace"
	"time"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/backend/gpudecode"
	"github.com/jxsl13/goai/backend/metal"
	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/nlp/gpu"
)

type options struct {
	model, tokens, tracePath string
	steps, events            int
	paged                    bool
	slow                     time.Duration
}

func main() {
	var o options
	flag.StringVar(&o.model, "model", "", "GGUF checkpoint")
	flag.StringVar(&o.tokens, "tokens", "", "JSON array of token ID arrays, one per sequence")
	flag.IntVar(&o.steps, "steps", 4, "number of trailing tokens per sequence to decode")
	flag.IntVar(&o.events, "events", 2048, "encoder samples per step (1–2048)")
	flag.BoolVar(&o.paged, "paged", true, "use shared F16 pages")
	flag.StringVar(&o.tracePath, "trace", "", "new file for the first slow ordinary step's Go execution trace")
	flag.DurationVar(&o.slow, "slow", 100*time.Millisecond, "ordinary step threshold for -trace")
	flag.Parse()
	if err := run(o, os.Stdout); err != nil {
		fmt.Fprintln(os.Stderr, "metalprofile:", err)
		os.Exit(1)
	}
}

type step struct {
	OrdinaryNS   time.Duration
	ProfiledNS   time.Duration
	GPUGapNS     time.Duration
	ValidationNS time.Duration
	LogitsSHA256 string
	Profile      backend.RecorderProfile
}

type report struct {
	Device        string
	Paged         bool
	PromptLengths []int
	Steps         []step
	TraceFile     string
	TraceStep     int
}

func run(o options, out io.Writer) error {
	if o.model == "" || o.tokens == "" || o.steps < 1 || o.events < 1 || o.events > 2048 || o.slow < 0 {
		return fmt.Errorf("provide -model and -tokens, positive -steps, 1–2048 events and a nonnegative threshold")
	}
	data, err := os.ReadFile(o.tokens)
	if err != nil {
		return err
	}
	var ids [][]int32
	if err := json.Unmarshal(data, &ids); err != nil {
		return err
	}
	if len(ids) < 1 || len(ids) > 512 {
		return fmt.Errorf("expected 1–512 sequences")
	}
	prompts := make([][]int32, len(ids))
	ctx := 0
	result := report{Device: metal.DeviceName(), Paged: o.paged}
	for i, row := range ids {
		if len(row) <= o.steps {
			return fmt.Errorf("sequence %d needs a prompt before its %d decode tokens", i, o.steps)
		}
		prompts[i] = row[:len(row)-o.steps]
		result.PromptLengths = append(result.PromptLengths, len(prompts[i]))
		ctx = max(ctx, len(row))
	}
	raw, err := gguf.OpenRawModel(o.model)
	if err != nil {
		return err
	}
	defer raw.Close()
	var opts []gpu.MetalBatchOption
	if o.paged {
		opts = append(opts, gpu.WithMetalKVPoolTokens(len(ids)*((ctx+31)/32)*32))
	}
	dec, err := gpu.NewBatchedMetalFromGGUF(raw, len(ids), ctx, opts...)
	if err != nil {
		return err
	}
	defer dec.Close()
	result.Steps = make([]step, o.steps)
	for _, profile := range []bool{false, true} {
		if err := replay(dec.(gpudecode.BatchedLlamaPrefiller), prompts, ids, profile, o, &result); err != nil {
			return err
		}
	}
	return json.NewEncoder(out).Encode(result)
}

func replay(dec gpudecode.BatchedLlamaPrefiller, prompts, ids [][]int32, profile bool, o options, result *report) error {
	seqs := make([]gpudecode.BatchSequence, len(ids))
	for i := range seqs {
		seqs[i] = dec.NewSequence()
		if seqs[i] == nil {
			return fmt.Errorf("no free slot for sequence %d", i)
		}
		defer seqs[i].Release()
	}
	if _, err := dec.Prefill(seqs, prompts); err != nil {
		return err
	}
	var flight *trace.FlightRecorder
	if !profile && o.tracePath != "" {
		flight = trace.NewFlightRecorder(trace.FlightRecorderConfig{MinAge: time.Second, MaxBytes: 16 << 20})
		if err := flight.Start(); err != nil {
			return err
		}
		defer flight.Stop()
	}
	tokens := make([]int32, len(ids))
	for i := range result.Steps {
		for j, row := range ids {
			tokens[j] = row[len(prompts[j])+i]
		}
		s := &result.Steps[i]
		var logits gpudecode.BatchLogits
		var err error
		region := trace.StartRegion(context.Background(), "metalprofile.Logits")
		start := time.Now()
		if profile {
			logits, s.Profile, err = gpu.ProfileMetalBatchStep(dec, seqs, tokens, o.events)
			s.ProfiledNS = time.Since(start)
			if i > 0 {
				prev := result.Steps[i-1].Profile.GPUEnd
				if prev > 0 && s.Profile.GPUStart >= prev {
					s.GPUGapNS = s.Profile.GPUStart - prev
				}
			}
		} else {
			logits, err = dec.Logits(seqs, tokens)
			s.OrdinaryNS = time.Since(start)
		}
		region.End()
		if err != nil {
			return fmt.Errorf("decode step %d: %w", i, err)
		}
		if flight != nil && result.TraceFile == "" && s.OrdinaryNS >= o.slow {
			if err := snapshot(flight, o.tracePath); err != nil {
				logits.Free()
				return err
			}
			result.TraceFile = o.tracePath
			result.TraceStep = i + 1
		}
		start = time.Now()
		digest, err := digestLogits(logits)
		logits.Free()
		if profile {
			s.ValidationNS = time.Since(start)
		}
		if err != nil {
			return err
		}
		if !profile {
			s.LogitsSHA256 = digest
		} else if digest != s.LogitsSHA256 {
			return fmt.Errorf("profiled logits differ at step %d", i)
		}
	}
	return nil
}

func digestLogits(logits gpudecode.BatchLogits) (string, error) {
	values := make([]float32, logits.Rows()*logits.Cols())
	if err := logits.DownloadF32(values); err != nil {
		return "", err
	}
	for i, v := range values {
		if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
			return "", fmt.Errorf("non-finite logit %d", i)
		}
	}
	h := sha256.New()
	if err := binary.Write(h, binary.LittleEndian, values); err != nil {
		return "", err
	}
	return fmt.Sprintf("%x", h.Sum(nil)), nil
}

func snapshot(flight *trace.FlightRecorder, path string) error {
	f, err := os.OpenFile(path, os.O_CREATE|os.O_EXCL|os.O_WRONLY, 0600)
	if err != nil {
		return err
	}
	_, writeErr := flight.WriteTo(f)
	closeErr := f.Close()
	if writeErr != nil {
		return writeErr
	}
	return closeErr
}
