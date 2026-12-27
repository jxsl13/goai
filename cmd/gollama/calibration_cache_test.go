package main

import (
	"bytes"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"reflect"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/internal/hwprobe"
	"github.com/jxsl13/goai/nlp"
	"github.com/jxsl13/goai/nlp/gpu"
	"github.com/jxsl13/goai/nlp/serve"
	"github.com/jxsl13/goai/tensor"
)

func TestCalibrationCacheKeyTracksRevisionModelAndPower(t *testing.T) {
	root := t.TempDir()
	key := calibrationKey{Version: calibrationVersion, Revision: "main", Model: "first", OnBattery: false, GoVersion: "go1.27.5", GPUName: "Apple M2 Pro", GPUCores: 19}
	original, err := key.file(root)
	if err != nil {
		t.Fatal(err)
	}
	for _, tc := range []struct {
		name   string
		update func(*calibrationKey)
	}{
		{"vision reservation", func(k *calibrationKey) { k.VisionBytes = 1 << 30 }},
		{"revision", func(k *calibrationKey) { k.Revision = "new" }},
		{"model", func(k *calibrationKey) { k.Model = "second" }},
		{"metadata", func(k *calibrationKey) { k.MetadataOverrides = "override" }},
		{"GPU family", func(k *calibrationKey) { k.GPUName = "Apple M4 Pro" }},
		{"power source", func(k *calibrationKey) { k.OnBattery = true }},
		{"low power", func(k *calibrationKey) { k.LowPower = true }},
		{"operating system", func(k *calibrationKey) { k.OSVersion = "new" }},
		{"KV storage", func(k *calibrationKey) { k.Q8 = true }},
		{"KV value storage", func(k *calibrationKey) { k.Q4Values = true }},
		{"admission profile", func(k *calibrationKey) { k.Profile = "latency" }},
		{"minimum stream rate", func(k *calibrationKey) { k.MinStreamTPS = 12 }},
	} {
		t.Run(tc.name, func(t *testing.T) {
			other := key
			tc.update(&other)
			path, err := other.file(root)
			if err != nil || path == original {
				t.Fatalf("cache key did not change: %q, %v", path, err)
			}
		})
	}
}

func TestCalibrationCacheIgnoresCorruptionAndProvisionalResults(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "record.json")
	cal := gpu.Calibration{Duration: time.Second, Decode: []gpu.DecodeTiming{{Streams: 1, KVTokens: 512, Step: 30 * time.Millisecond}}}
	if err := os.WriteFile(path, []byte("{incomplete"), 0o600); err != nil {
		t.Fatal(err)
	}
	var warnings bytes.Buffer
	if cachedStartupCalibration(path, &warnings) != nil || !bytes.Contains(warnings.Bytes(), []byte("ignoring calibration cache")) {
		t.Fatalf("corrupt cache did not fall back with warning: %q", warnings.String())
	}
	if err := writeCalibration(path, calibrationRecord{Calibration: &cal}); err != nil {
		t.Fatal(err)
	}
	for range 3 {
		start := time.Now()
		loaded, err := readCalibration(path)
		if err != nil || (loaded == nil || !reflect.DeepEqual(loaded.Calibration, &cal)) {
			t.Fatalf("loaded %+v, want %+v (%v)", loaded, cal, err)
		}
		t.Logf("cache lookup took %s", time.Since(start))
	}
	provisional := cal
	provisional.Provisional = true
	provisional.Duration *= 2
	if err := writeCalibration(path, calibrationRecord{Calibration: &provisional}); err != nil {
		t.Fatal(err)
	}
	loaded, err := readCalibration(path)
	files, filesErr := os.ReadDir(dir)
	if err != nil || (loaded == nil || !reflect.DeepEqual(loaded.Calibration, &cal)) || filesErr != nil || len(files) != 1 {
		t.Fatalf("expected one intact cache file, got %+v and %v (%v, %v)", loaded, files, err, filesErr)
	}
}

func TestCalibrationFlagsAndAuthenticatedProps(t *testing.T) {
	cfg, err := parseSettings([]string{"-m", "fixture", "--calibrate", "only", "--calibrate-budget", "350ms", "--profile", "latency",
		"--kv-type", "f16", "--fit", "off", "--fit-target", "1024", "--fit-ctx", "8192", "--min-stream-tps", "14", "--api-prefix", "/ai", "--api-key", "test"}, io.Discard, func(key string) (string, bool) {
		return "off", key == "GOAI_CALIBRATE"
	})
	if err != nil {
		t.Fatal(err)
	}
	if p := cfg.planning; p.calibrate != calibrationOnly || p.calibrateBudget != 350*time.Millisecond || p.fitContext != 8192 ||
		p.fitMarginMiB != 1024 || !p.fitOff || p.profile != "latency" || p.minStreamTPS != 14 || p.q8KV || !cfg.userSet["kv-type"] {
		t.Fatalf("parsed %+v", p)
	}
	want := serverProperties{TotalSlots: 8, Context: 4096, Plan: &planProperties{Adaptive: true, Profile: "latency"}}
	handler := cfg.wrapHandler(withProperties(http.NotFoundHandler(), want))
	req := httptest.NewRequest(http.MethodGet, "/ai/props", nil)
	unauthed := httptest.NewRecorder()
	handler.ServeHTTP(unauthed, req)
	if unauthed.Code != http.StatusUnauthorized {
		t.Fatalf("unauthenticated props status %d", unauthed.Code)
	}
	req.Header.Set("Authorization", "Bearer test")
	authed := httptest.NewRecorder()
	handler.ServeHTTP(authed, req)
	var got serverProperties
	if err := json.Unmarshal(authed.Body.Bytes(), &got); authed.Code != http.StatusOK || err != nil || !reflect.DeepEqual(got, want) {
		t.Fatalf("props HTTP %d: %+v (%v)", authed.Code, got, err)
	}
}

func TestCalibrationUsesMeasuredLookupCrossover(t *testing.T) {
	cal := &gpu.Calibration{Speculation: []gpu.SpeculationTiming{
		{Streams: 1, Proposed: 10, Ordinary: time.Second, Adaptive: 500 * time.Millisecond, MatchesOutput: true},
		{Streams: 4, Proposed: 20, Ordinary: time.Second, Adaptive: 900 * time.Millisecond, MatchesOutput: false},
	}}
	if mode, limit := chooseSpeculation(cal, settings{}); mode != gpu.SpeculativeAuto || limit != 4 {
		t.Fatalf("measured lookup policy = %s/%d", mode, limit)
	}
	user := settings{speculative: gpu.SpeculativePromptLookup, userSet: map[string]bool{"speculative": true}}
	if mode, limit := chooseSpeculation(cal, user); mode != gpu.SpeculativePromptLookup || limit != 0 {
		t.Fatalf("explicit lookup policy = %s/%d", mode, limit)
	}
}

func TestLoRACalibrationLayout(t *testing.T) {
	path := filepath.Join(t.TempDir(), "adapter.gguf")
	base := filepath.Join(t.TempDir(), "base.gguf")
	if err := gguf.WriteFile(base, &gguf.File{Version: 3, Metadata: map[string]any{"general.architecture": "llama"},
		Tensors: map[string]*tensor.Tensor{"blk.0.attn_q.weight": tensor.New(tensor.F32, tensor.Shape{256, 256})}}); err != nil {
		t.Fatal(err)
	}
	raw, err := gguf.OpenRawModel(base)
	if err != nil {
		t.Fatal(err)
	}
	defer raw.Close()
	keyFor := func(target string, rank int, scale float32) string {
		t.Helper()
		a := &nlp.LoRAAdapter{Arch: "llama", Pairs: map[string]nlp.LoRAPair{
			target: {A: tensor.New(tensor.F32, tensor.Shape{rank, 256}), B: tensor.New(tensor.F32, tensor.Shape{256, rank})},
		}}
		meta, ts := nlp.LoRAToGGUF(a)
		if err := gguf.WriteFile(path, &gguf.File{Version: 3, Metadata: meta, Tensors: ts}); err != nil {
			t.Fatal(err)
		}
		cfg := settings{lora: []serve.LoRAAdapter{{Path: path, Scale: scale}}}
		if err := cfg.loadBatchOptions(raw); err != nil {
			t.Fatal(err)
		}
		key, err := makeCalibrationKey(raw, base, hwprobe.Host{}, cfg)
		if err != nil {
			t.Fatal(err)
		}
		if len(cfg.batchOptions) != 1 || key.BatchLayout == "" {
			t.Fatal("missing adapter layout")
		}
		return key.BatchLayout
	}
	const query = "blk.0.attn_q.weight"
	key := keyFor(query, 8, 1)
	if keyFor(query, 8, 1) != key || keyFor(query, 8, 0) == key || keyFor(query, 16, 1) == key || keyFor("blk.0.ffn_gate.weight", 8, 1) == key {
		t.Fatal("calibration identity must follow adapter targets, ranks and scales")
	}
}

func TestCacheStoresMixedChunkSeparately(t *testing.T) {
	path := filepath.Join(t.TempDir(), "calibration.json")
	cal := &gpu.Calibration{
		Duration: time.Second,
		Decode:   []gpu.DecodeTiming{{Streams: 1, Step: 30 * time.Millisecond}},
		Prompt:   []gpu.PromptTiming{{Rows: 256, Prefill: time.Second}, {Rows: 32, Active: 1, Mixed: 145 * time.Millisecond}},
	}
	if err := writeCalibration(path, calibrationRecord{Calibration: cal}); err != nil {
		t.Fatal(err)
	}
	got, err := readCalibration(path)
	if err != nil || got == nil || !reflect.DeepEqual(got.Calibration, cal) {
		t.Fatalf("round trip: %+v, %v", got, err)
	}
	if rows := choosePrefill(got.Calibration, settings{}); rows != 256 {
		t.Fatalf("prefill rows %d", rows)
	}
	if rows, _ := choosePromptChunk(got.Calibration, AdmissionPolicy{StallBudget: 100 * time.Millisecond}, 4, 512); rows != 22 {
		t.Fatalf("mixed rows %d", rows)
	}
	cal.Prompt[1].Active = 0
	if cacheableCalibration(cal) {
		t.Fatal("accepted a mixed-only sample without a decoding stream")
	}
}

func TestYaRNCalibrationKey(t *testing.T) {
	path := filepath.Join(t.TempDir(), "model.gguf")
	if err := gguf.WriteFile(path, &gguf.File{Version: 3, Metadata: map[string]any{"general.architecture": "qwen3", "qwen3.rope.scaling.type": "yarn", "qwen3.rope.scaling.factor": float32(4)}, Tensors: map[string]*tensor.Tensor{"w": tensor.New(tensor.F32, tensor.Shape{2})}}); err != nil {
		t.Fatal(err)
	}
	keyFor := func(args ...string) string {
		t.Helper()
		raw, err := gguf.OpenRawModel(path)
		if err != nil {
			t.Fatal(err)
		}
		defer raw.Close()
		cfg, err := parseSettings(append([]string{"-m", path}, args...), io.Discard, noEnvironment)
		if err != nil {
			t.Fatal(err)
		}
		if err := overrideMetadata(raw, cfg); err != nil {
			t.Fatal(err)
		}
		key, err := makeCalibrationKey(raw, path, hwprobe.Host{}, cfg)
		if err != nil {
			t.Fatal(err)
		}
		return key.MetadataOverrides
	}
	base := keyFor()
	if keyFor("--yarn-attn-factor", "2") != base {
		t.Fatal("ignored flag changed calibration identity")
	}
	seen := map[string]bool{base: true}
	for _, args := range [][]string{{"--yarn-orig-ctx", "4096"}, {"--yarn-beta-fast", "16"}, {"--yarn-beta-slow", "2"}, {"--yarn-ext-factor", "1"}} {
		key := keyFor(args...)
		if seen[key] {
			t.Errorf("reused calibration after %v", args)
		}
		seen[key] = true
	}
}

func TestCalibrationCachePreservesWideAdmissionKnee(t *testing.T) {
	cal := &gpu.Calibration{Duration: time.Second}
	for _, point := range []struct{ width, ms int }{{1, 32}, {2, 49}, {4, 50}, {8, 53}, {16, 79}, {32, 139}, {17, 117}, {64, 281}} {
		cal.Decode = append(cal.Decode, gpu.DecodeTiming{Streams: point.width, KVTokens: 512 * point.width, Step: time.Duration(point.ms) * time.Millisecond})
	}
	for _, width := range []int{1, 4, 16} {
		cal.Decode = append(cal.Decode, gpu.DecodeTiming{Streams: width, KVTokens: 16384 * width, Step: time.Second, Estimated: true})
	}
	path := filepath.Join(t.TempDir(), "wide.json")
	if err := writeCalibration(path, calibrationRecord{Calibration: cal}); err != nil {
		t.Fatal(err)
	}
	record, err := readCalibration(path)
	if err != nil || record == nil || !reflect.DeepEqual(record.Calibration, cal) {
		t.Fatalf("wide grid did not survive cache round trip: %+v, %v", record, err)
	}
	policy := AdmissionPolicy{MinStreamTPS: 5.3, MinThroughputGain: 0.01, cost: gpu.FitDecodeCost(record.Calibration.Decode, 0, 0)}
	state := gpu.AdmissionState{Running: 16, KVTokens: 16 * 512, CandidatePrompt: 512}
	if policy.permits(state) {
		t.Fatal("admitted a slower seventeenth stream")
	}
}

func TestStartupCacheRemembersRecoveredPool(t *testing.T) {
	path := filepath.Join(t.TempDir(), "calibration.json")
	cal := &gpu.Calibration{Duration: time.Second, Decode: []gpu.DecodeTiming{{Streams: 1, Step: 30 * time.Millisecond}},
		Prompt: []gpu.PromptTiming{{Rows: 32, Active: 1, Mixed: 141 * time.Millisecond}}}
	start := startupPlan{Source: "fresh", CachePath: path, Plan: Plan{PoolBytes: 6 * gib}, cache: calibrationRecord{Calibration: cal}}
	if err := start.saveStartupCalibration(settings{}); err != nil {
		t.Fatal(err)
	}
	observed := []decodeObservation{{Streams: 1, KVTokens: 512, Step: 31 * time.Millisecond, Samples: matureDecodeSamples}}
	if err := saveServingCalibration(path, calibrationRecord{}, observed); err != nil {
		t.Fatal(err)
	}
	start.Source = "cache"
	check := func(cfg settings, planned, want int64) {
		t.Helper()
		start.Plan.PoolBytes = planned
		if err := start.saveStartupCalibration(cfg); err != nil {
			t.Fatal(err)
		}
		got, err := readCalibration(path)
		if err != nil || got == nil || got.PoolBytes != want || !reflect.DeepEqual(got.Observed, observed) || !reflect.DeepEqual(got.Calibration, cal) {
			t.Fatalf("cached %+v err %v, want %d", got, err, want)
		}
	}
	check(settings{}, 8*gib, 8*gib)
	check(settings{}, 5*gib, 8*gib)
	check(settings{}, 15*gib/2, 15*gib/2)
	check(settings{}, 8*gib, 8*gib)
	check(settings{totalContext: 4096}, 9*gib, 8*gib)
	check(settings{userSet: map[string]bool{"fit-target": true}}, 9*gib, 8*gib)
	if rows := choosePrefill(cal, settings{}); rows != defaultPrefillRows {
		t.Fatalf("mixed-only timing changed standalone width to %d", rows)
	}
	rows, reason := choosePromptChunk(cal, AdmissionPolicy{StallBudget: 125 * time.Millisecond}, 10, 512)
	if rows != 28 || !strings.Contains(reason, "141ms") || !strings.Contains(reason, "125ms") {
		t.Fatalf("mixed chunk %d: %s", rows, reason)
	}
}

func TestCalibrationCacheKeyUsesEffectiveSettings(t *testing.T) {
	root := t.TempDir()
	path := filepath.Join(root, "model.gguf")
	if err := gguf.WriteFile(path, &gguf.File{Version: 3, Metadata: map[string]any{"general.architecture": "llama"},
		Tensors: map[string]*tensor.Tensor{"w": tensor.New(tensor.F32, tensor.Shape{2})}}); err != nil {
		t.Fatal(err)
	}
	raw, err := gguf.OpenRawModel(path)
	if err != nil {
		t.Fatal(err)
	}
	defer raw.Close()
	cachePath := func(args ...string) string {
		t.Helper()
		cfg, err := parseSettings(append([]string{"-m", path}, args...), io.Discard, noEnvironment)
		if err != nil {
			t.Fatal(err)
		}
		key, err := makeCalibrationKey(raw, path, hwprobe.Host{}, cfg)
		if err != nil {
			t.Fatal(err)
		}
		file, err := key.file(root)
		if err != nil {
			t.Fatal(err)
		}
		return file
	}
	normal := cachePath()
	if cachePath("--fast-cached-attention") == normal || cachePath("--fast-cached-attention=false") != normal {
		t.Fatal("attention reduction must distinguish calibration keys only when enabled")
	}
	if normal != cachePath("--fit", "on") || normal != cachePath("--fit-ctx", "0") {
		t.Fatal("explicit fit defaults changed calibration identity")
	}
	fitKeys := []string{normal, cachePath("--fit", "off"), cachePath("--fit-ctx", "32768"),
		cachePath("--fit-target", "0"), cachePath("--fit-target", "2048")}
	slices.Sort(fitKeys)
	if len(slices.Compact(fitKeys)) != len(fitKeys) {
		t.Fatal("different memory fit settings shared a calibration key")
	}
	if cachePath("-fitt", "2048", "-fitc", "8192") != cachePath("--fit-target", "2048", "--fit-ctx", "8192") {
		t.Fatal("fit aliases changed calibration identity")
	}
	off := cachePath("--speculative", "off")
	if normal == off || normal != cachePath("--speculative", "auto") || off != cachePath("--spec-type", "none") {
		t.Fatal("automatic and fixed speculation must use distinct keys, including aliases")
	}
	if normal != cachePath("-ub", "0") || cachePath("-b", "64") != cachePath("-b", "64", "--ubatch-size", "0") {
		t.Fatal("automatic microbatch changed calibration identity")
	}
	narrow := cachePath("-ub", "8")
	if narrow == normal || narrow == cachePath("-ub", "16") || narrow != cachePath("-b", "8", "-ub", "16") {
		t.Fatal("calibration identity must follow the effective token budget")
	}
	brief := cachePath("--calibrate-budget", "5s")
	if normal == brief {
		t.Fatal("abbreviated probe reused the default calibration key")
	}
	if cachePath("--calibrate-budget", "20s") != normal || cachePath("--calibrate", "only", "--calibrate-budget", "5000ms") != brief {
		t.Fatal("equivalent calibration budgets must share measurements")
	}
}

func TestCalibrationTracksSeparateDraft(t *testing.T) {
	root := t.TempDir()
	open := func(name string, width int) *gguf.RawFileHandle {
		t.Helper()
		path := filepath.Join(root, name)
		if err := gguf.WriteFile(path, &gguf.File{Version: 3, Metadata: map[string]any{"general.architecture": "llama"}, Tensors: map[string]*tensor.Tensor{"w": tensor.New(tensor.F32, tensor.Shape{width})}}); err != nil {
			t.Fatal(err)
		}
		raw, err := gguf.OpenRawModel(path)
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(func() { raw.Close() })
		return raw
	}
	target := open("target.gguf", 3)
	first := open("a.gguf", 2)
	second := open("b.gguf", 4)
	file := func(raw *gguf.RawFileHandle, rows int, q8 bool) string {
		t.Helper()
		cfg := settings{speculative: gpu.SpeculativeDraft, draftRaw: raw, draft: draftSettings{microBatch: rows, q8KV: q8}}
		k, err := makeCalibrationKey(target, "", hwprobe.Host{}, cfg)
		if err != nil {
			t.Fatal(err)
		}
		path, err := k.file(root)
		if err != nil {
			t.Fatal(err)
		}
		return path
	}
	keys := []string{file(first, 0, false), file(second, 0, false), file(first, 0, true), file(first, 64, false), file(first, 512, false)}
	slices.Sort(keys)
	if len(slices.Compact(keys)) != len(keys) {
		t.Fatal("different draft reservations shared a calibration key")
	}
	if file(first, 512, false) != file(first, 2048, false) {
		t.Fatal("equivalent capped draft batches changed identity")
	}
}

func TestCalibrationCacheFullProbeGrid(t *testing.T) {
	cal := &gpu.Calibration{Duration: time.Second, Decode: []gpu.DecodeTiming{{Streams: 1, Step: time.Millisecond}}}
	for _, rows := range []int{256, 512, 1024} {
		cal.Prompt = append(cal.Prompt, gpu.PromptTiming{Rows: rows, Prefill: time.Second})
	}
	for _, rows := range []int{32, 31} {
		cal.Prompt = append(cal.Prompt, gpu.PromptTiming{Rows: rows, Active: 1, Mixed: time.Millisecond})
	}
	for _, width := range []int{1, 4, 8, 16, 32} {
		cal.Speculation = append(cal.Speculation, gpu.SpeculationTiming{Streams: width, Proposed: 8, Ordinary: 2 * time.Second, Adaptive: time.Second, MatchesOutput: true})
	}
	if _, limit := chooseSpeculation(cal, settings{}); limit != 33 {
		t.Fatalf("32-stream win stopped at %d", limit)
	}
	cal.Speculation[4].Proposed = 0
	if _, limit := chooseSpeculation(cal, settings{}); limit != 17 {
		t.Fatalf("empty probe extended 16-stream win to %d", limit)
	}
	cal.Speculation[4].Proposed = 8
	cal.Speculation[4].Adaptive = 3 * time.Second
	path := filepath.Join(t.TempDir(), "probe.json")
	if err := writeCalibration(path, calibrationRecord{Calibration: cal}); err != nil {
		t.Fatal(err)
	}
	got, err := readCalibration(path)
	if err != nil || got == nil || !reflect.DeepEqual(got.Calibration, cal) {
		t.Fatalf("round trip: %+v, %v", got, err)
	}
	if _, limit := chooseSpeculation(got.Calibration, settings{}); limit != 32 {
		t.Fatalf("lookup limit %d, want 32", limit)
	}
}

func TestFreshCalibrationPreservesServingUpdatesUnlessForced(t *testing.T) {
	path := filepath.Join(t.TempDir(), "calibration.json")
	observed := []decodeObservation{{Streams: 1, KVTokens: 512, Step: 35 * time.Millisecond, Samples: matureDecodeSamples}}
	if err := saveServingCalibration(path, calibrationRecord{}, observed); err != nil {
		t.Fatal(err)
	}
	cal := &gpu.Calibration{Duration: time.Second, Decode: []gpu.DecodeTiming{{Streams: 1, Step: 30 * time.Millisecond}}}
	for _, mode := range []calibrationMode{calibrationAuto, calibrationForce} {
		start := startupPlan{Source: "fresh", CachePath: path, cache: calibrationRecord{Calibration: cal}}
		if err := start.saveStartupCalibration(settings{planning: plannerSettings{calibrate: mode}}); err != nil {
			t.Fatal(err)
		}
		record, err := readCalibration(path)
		if err != nil || record == nil || !reflect.DeepEqual(record.Calibration, cal) {
			t.Fatalf("mode %s: got %+v, %v", mode, record, err)
		}
		if mode == calibrationForce {
			observed = nil
		}
		if !slices.Equal(record.Observed, observed) {
			t.Fatalf("mode %s: got %+v, want %+v", mode, record.Observed, observed)
		}
	}
}
