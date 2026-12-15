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
	"testing"
	"time"

	"github.com/jxsl13/goai/nlp/gpu"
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
		{"revision", func(k *calibrationKey) { k.Revision = "new" }},
		{"model", func(k *calibrationKey) { k.Model = "second" }},
		{"GPU family", func(k *calibrationKey) { k.GPUName = "Apple M4 Pro" }},
		{"power source", func(k *calibrationKey) { k.OnBattery = true }},
		{"low power", func(k *calibrationKey) { k.LowPower = true }},
		{"operating system", func(k *calibrationKey) { k.OSVersion = "new" }},
		{"KV storage", func(k *calibrationKey) { k.Q8 = true }},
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
