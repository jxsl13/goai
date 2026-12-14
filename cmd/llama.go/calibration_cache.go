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

	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/internal/atomicfile"
	"github.com/jxsl13/goai/internal/checkpoint"
	"github.com/jxsl13/goai/internal/hwprobe"
	"github.com/jxsl13/goai/nlp/gpu"
)

const calibrationVersion = 1

type calibrationKey struct {
	Version                                        int
	Revision, GoVersion, Model, GPUName, OSVersion string
	GPUCores                                       int
	OnBattery, LowPower, Q8                        bool
	Parallel, Context, SlotContext, LoadMode       int
	PoolBytes                                      int64
	Paged                                          string
}

func makeCalibrationKey(raw *gguf.RawFileHandle, path string, host hwprobe.Host, cfg settings) (calibrationKey, error) {
	key := calibrationKey{
		Version: calibrationVersion,
		GPUName: host.GPUName, GPUCores: host.GPUCores, OSVersion: host.OSVersion,
		OnBattery: host.OnBattery, LowPower: host.LowPower, Q8: cfg.planning.q8KV,
		Parallel: cfg.parallel, Context: cfg.totalContext, SlotContext: cfg.slotContext,
		PoolBytes: cfg.kvPoolBytes, LoadMode: int(cfg.loadMode),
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
	if cfg.modelSource.Repo != "" {
		if sum, ok := checkpoint.VerifiedFingerprint(path); ok {
			key.Model = "sha256:" + sum
			return key, nil
		}
	}
	fingerprint, err := raw.Fingerprint()
	if err != nil {
		return key, err
	}
	key.Model = "gguf:" + hex.EncodeToString(fingerprint[:])
	return key, nil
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
	Calibration gpu.Calibration
}

func readCalibration(path string) (*gpu.Calibration, error) {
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
	if record.Version != calibrationVersion || !cacheableCalibration(&record.Calibration) {
		return nil, errors.New("invalid or provisional calibration record")
	}
	return &record.Calibration, nil
}

func writeCalibration(path string, value *gpu.Calibration) error {
	if !cacheableCalibration(value) {
		return nil
	}
	return atomicfile.Write(path, func(file *os.File) error {
		return json.NewEncoder(file).Encode(calibrationRecord{Version: calibrationVersion, Calibration: *value})
	})
}

func cacheableCalibration(cal *gpu.Calibration) bool {
	if cal == nil || cal.Provisional || cal.Duration <= 0 || len(cal.Decode) == 0 || len(cal.Decode) > 10 ||
		len(cal.Prompt) > 3 || len(cal.Speculation) > 4 {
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
		if timing.Rows < 1 || timing.Rows > 1024 || timing.Active < 0 || timing.Active > 64 || timing.Prefill <= 0 || timing.Mixed < 0 {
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
