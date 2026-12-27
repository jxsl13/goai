package main

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"runtime"
	"runtime/debug"
	"time"

	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/internal/atomicfile"
	"github.com/jxsl13/goai/internal/checkpoint"
	"github.com/jxsl13/goai/internal/hwprobe"
	"github.com/jxsl13/goai/nlp/gpu"
)

const calibrationVersion = 1

type draftCalibrationKey struct {
	Model      string
	Q8         bool
	MicroBatch int
}

type calibrationKey struct {
	FastCachedAttention bool `json:",omitempty"`
	// The separate draft reserves memory before the target probe runs.
	Draft *draftCalibrationKey `json:",omitempty"`

	// Fit constraints determine which widths the probe can measure.
	// An explicit zero margin differs from the automatic host reserve.
	FitOff       bool   `json:",omitempty"`
	FitContext   int    `json:",omitempty"`
	FitTargetMiB *int64 `json:",omitempty"`

	// A shorter probe can leave wider decode points unmeasured, limiting
	// admission even when a later launch has time for the full grid.
	Budget                                         time.Duration
	TokenBudget                                    int
	Speculation                                    gpu.SpeculativeMode
	VisionBytes                                    int64  `json:",omitempty"`
	MetadataOverrides                              string `json:",omitempty"`
	BatchLayout                                    string `json:",omitempty"`
	Version                                        int
	Revision, GoVersion, Model, GPUName, OSVersion string
	GPUCores                                       int
	OnBattery, LowPower, Q8                        bool
	Q4Values                                       bool `json:",omitempty"`
	Parallel, Context, SlotContext, LoadMode       int
	PoolBytes                                      int64
	Paged, Profile                                 string
	MinStreamTPS                                   float64
}

func makeCalibrationKey(raw *gguf.RawFileHandle, path string, host hwprobe.Host, cfg settings) (calibrationKey, error) {
	key := calibrationKey{
		FastCachedAttention: cfg.fastCachedAttention,
		FitOff:              cfg.planning.fitOff, FitContext: cfg.planning.fitContext,
		Budget: cfg.planning.calibrateBudget, TokenBudget: cfg.explicitTokenBudget(), Speculation: cfg.speculative,
		VisionBytes: cfg.planning.vision.fixed, Version: calibrationVersion, BatchLayout: cfg.batchLayout,
		GPUName: host.GPUName, GPUCores: host.GPUCores, OSVersion: host.OSVersion,
		OnBattery: host.OnBattery, LowPower: host.LowPower, Q8: cfg.planning.q8KV, Q4Values: cfg.planning.q4Values,
		Parallel: cfg.parallel, Context: cfg.totalContext, SlotContext: cfg.slotContext,
		PoolBytes: cfg.kvPoolBytes, LoadMode: int(cfg.loadMode),
		Profile: cfg.planning.profile, MinStreamTPS: cfg.planning.minStreamTPS,
	}
	if cfg.userSet["fit-target"] {
		key.FitTargetMiB = new(cfg.planning.fitMarginMiB)
	}
	// The checkpoint fingerprint only covers the original file. Include
	// overrides before either the local or verified-download cache lookup.
	arch, _ := raw.Metadata["general.architecture"].(string)
	prefix := arch + ".rope.scaling."
	yarn := cfg.yarn.changesModel() && raw.Metadata[prefix+"type"] == "yarn"
	if yarn || len(cfg.kvOverrides) > 0 || cfg.ropeFreqBase != 0 || cfg.ropeFreqScale != 0 || cfg.ropeScaling != "" {
		digest := sha256.New()
		for _, override := range cfg.kvOverrides {
			fmt.Fprintf(digest, "%q %T %#v\n", override.key, override.value, override.value)
		}
		fmt.Fprintf(digest, "rope %g %g %q", cfg.ropeFreqBase, cfg.ropeFreqScale, cfg.ropeScaling)
		if yarn {
			for _, name := range []string{"original_context_length", "yarn_ext_factor", "yarn_beta_fast", "yarn_beta_slow"} {
				fmt.Fprintf(digest, "%s=%v\n", name, raw.Metadata[prefix+name])
			}
		}
		key.MetadataOverrides = hex.EncodeToString(digest.Sum(nil))
	}
	if cfg.userSet["kv-unified"] {
		if cfg.unifiedKV {
			key.Paged = "on"
		} else {
			key.Paged = "off"
		}
	}
	info, ok := debug.ReadBuildInfo()
	key.GoVersion = runtime.Version()
	dirty := false
	if ok {
		for _, setting := range info.Settings {
			switch setting.Key {
			case "vcs.revision":
				key.Revision = setting.Value
			case "vcs.modified":
				dirty = setting.Value == "true"
			}
		}
		if dirty {
			key.Revision += "+dirty"
		}
	}
	if !ok || key.Revision == "" || dirty {
		executable, err := os.Executable()
		if err != nil {
			return key, err
		}
		meta, err := os.Stat(executable)
		if err != nil {
			return key, err
		}
		key.Revision += fmt.Sprintf("/%d/%d", meta.Size(), meta.ModTime().UnixNano())
	}
	if cfg.draftRaw != nil {
		model, err := calibrationFingerprint(cfg.draftRaw, cfg.draft.path, cfg.draft.repo != "")
		if err != nil {
			return key, fmt.Errorf("draft fingerprint: %w", err)
		}
		key.Draft = &draftCalibrationKey{Model: model, Q8: cfg.draft.q8KV, MicroBatch: min(cfg.draft.microBatch, defaultPrefillRows)}
	}
	// A verified download covers only its own file, not extra shards.
	verified := (cfg.modelSource.Repo != "" || cfg.modelSource.Docker != "") && len(cfg.shards) == 0
	var err error
	key.Model, err = calibrationFingerprint(raw, path, verified)
	return key, err
}

func calibrationFingerprint(raw *gguf.RawFileHandle, path string, verified bool) (string, error) {
	if verified {
		if sum, ok := checkpoint.VerifiedFingerprint(path); ok {
			return "sha256:" + sum, nil
		}
	}
	if isMLXCheckpoint(path) {
		fingerprint, err := mlxFingerprint(path)
		if err != nil {
			return "", err
		}
		return "mlx:" + hex.EncodeToString(fingerprint[:]), nil
	}
	fingerprint, err := raw.Fingerprint()
	if err != nil {
		return "", err
	}
	return "gguf:" + hex.EncodeToString(fingerprint[:]), nil
}

func (key calibrationKey) file(cacheDir string) (string, error) {
	data, err := json.Marshal(key)
	if err != nil {
		return "", err
	}
	sum := sha256.Sum256(data)
	return filepath.Join(cacheDir, "goai", "calibration", fmt.Sprintf("v%d", key.Version), hex.EncodeToString(sum[:])+".json"), nil
}

type calibrationRecord struct {
	Version     int
	PoolBytes   int64               `json:",omitempty"`
	Calibration *gpu.Calibration    `json:",omitempty"`
	Observed    []decodeObservation `json:",omitempty"`
}

func readCalibration(path string) (*calibrationRecord, error) {
	f, err := os.Open(path)
	if errors.Is(err, os.ErrNotExist) {
		return nil, nil
	}
	if err != nil {
		return nil, err
	}
	defer f.Close()
	const maxRecord = 64 << 10
	content, err := io.ReadAll(io.LimitReader(f, maxRecord+1))
	if err != nil {
		return nil, err
	}
	if len(content) > maxRecord {
		return nil, errors.New("calibration cache exceeds the record size limit")
	}
	var record calibrationRecord
	if err := json.Unmarshal(content, &record); err != nil {
		return nil, err
	}
	if record.Version != calibrationVersion || !record.cacheable() {
		return nil, errors.New("invalid or provisional calibration record")
	}
	return &record, nil
}

func writeCalibration(path string, value calibrationRecord) error {
	if !value.cacheable() {
		return nil
	}
	value.Version = calibrationVersion
	return atomicfile.Write(path, func(file *os.File) error {
		return json.NewEncoder(file).Encode(value)
	})
}

func saveServingCalibration(path string, initial calibrationRecord, observed []decodeObservation) error {
	unlock, err := lockCalibration(path)
	if err != nil {
		return err
	}
	defer unlock()
	latest, err := readCalibration(path)
	if err == nil && latest != nil {
		initial = *latest
	}
	// Keep the full startup probe alongside the live bucket estimates.
	combined := collectDecodeObservations(initial.Observed)
	for _, point := range observed {
		combined[decodeBucketAt(point.Streams, point.KVTokens)] = point
	}
	initial.Observed = combined.matureSamples()
	return writeCalibration(path, initial)
}

func (r calibrationRecord) cacheable() bool {
	if r.PoolBytes < 0 || r.PoolBytes > 0 && r.Calibration == nil ||
		(r.Calibration != nil && !cacheableCalibration(r.Calibration)) ||
		(r.Calibration == nil && len(r.Observed) == 0) || len(r.Observed) > maxPersistedDecodeBuckets {
		return false
	}
	seen := make(map[decodeBucket]struct{}, len(r.Observed))
	for _, observation := range r.Observed {
		if observation.Samples != matureDecodeSamples || observation.Streams < 1 || observation.Streams > maxMetalSlots ||
			observation.KVTokens < 0 || observation.Step <= 0 {
			return false
		}
		bucket := decodeBucketAt(observation.Streams, observation.KVTokens)
		if _, exists := seen[bucket]; exists {
			return false
		}
		seen[bucket] = struct{}{}
	}
	return true
}
func cacheableCalibration(cal *gpu.Calibration) bool {
	if cal == nil || cal.Provisional || cal.Duration <= 0 || len(cal.Decode) == 0 || len(cal.Decode) > 11 ||
		len(cal.Prompt) > 5 || len(cal.Speculation) > 5 {
		return false
	}
	anchor := false
	for _, timing := range cal.Decode {
		if timing.Streams < 1 || timing.Streams > 64 || timing.KVTokens < 0 || timing.Step <= 0 {
			return false
		}
		anchor = anchor || timing.Streams == 1 && !timing.Estimated
	}
	for _, timing := range cal.Prompt {
		if timing.Rows < 1 || timing.Rows > maxCalibrationPromptRows || timing.Active < 0 || timing.Active > 64 || timing.Prefill < 0 || timing.Mixed < 0 ||
			(timing.Prefill == 0 && (timing.Mixed == 0 || timing.Active == 0)) {
			return false
		}
	}
	for _, timing := range cal.Speculation {
		if timing.Streams < 1 || timing.Streams > 64 || timing.Proposed < 0 || timing.Ordinary <= 0 || timing.Adaptive <= 0 {
			return false
		}
	}
	if cache := cal.WeightCache; cache != nil && (cache.Bytes <= 0 || cache.Uncached <= 0 || cache.Cached <= 0) {
		return false
	}
	return anchor
}
