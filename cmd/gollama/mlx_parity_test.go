package main

import (
	"crypto/sha256"
	"encoding/binary"
	"encoding/json"
	"fmt"
	"io"
	"math"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/jxsl13/goai/nlp/gpu"
)

func mlxReportPrompt(blocks int) string {
	// Same input as internal/benchcompare/omlx_prefill.py for the given block count.
	const report = "A regional library network exchanges books, magazines, and teaching kits. " +
		"Analysts record circulation, delivery time, travel distance, and the number " +
		"of library visits. They compare two routes and report their observations " +
		"each week. Branches keep a copy of the transfer log so staff can check " +
		"delivery dates and plan their collections. "
	return "Branch 0. " + strings.Repeat(report, blocks) + "\nContinue the report with concrete examples."
}

// The reference IDs are the winners of a causal FP32 forward pass using
// explicitly dequantized MLX weights. See docs/perf-notes-omlx.md.
func TestMLXQwen35ReportParity(t *testing.T) {
	path := os.Getenv("GOAI_TEST_MLX_QWEN35_9B")
	if path == "" {
		t.Skip("set GOAI_TEST_MLX_QWEN35_9B to the Qwen3.5-9B-4bit folder")
	}
	checkMLXReports(t, path, mlxReportCase{
		blocks: 8, tokens: 508,
		digest: "ae7d4907736b2cb221b77078f217c3735f9c982eee15a5d37bf206a923a8d320",
		want: []int{
			271, 8160, 513, 13769, 9989, 89712, 1204, 279,
			14689, 6522, 3790, 25224, 3018, 383, 279, 11176,
			7246, 25, 271, 13962, 12996, 220, 16, 25,
			561, 328, 11635, 9009, 392, 1908, 1, 18142,
		},
	})
}

type mlxReportCase struct {
	blocks, tokens int
	digest         string
	want           []int
}

func checkMLXReports(t *testing.T, path string, cases ...mlxReportCase) {
	t.Helper()
	cfg, err := parseSettings([]string{"-m", path, "-np", "1", "-c", "4096", "--no-mmproj", "--no-warmup", "--calibrate", "off", "--spec-type", "none", "--no-cache-prompt"}, io.Discard, noEnvironment)
	if err != nil {
		t.Fatal(err)
	}
	raw, err := openMLXCheckpoint(path)
	if err != nil {
		t.Fatal(err)
	}
	defer raw.Close()
	m, release, _, err := loadServeModel(t.Context(), raw, path, cfg)
	if err != nil {
		t.Fatal(err)
	}
	defer release(true)

	for _, tc := range cases {
		t.Run(fmt.Sprintf("%d_tokens", tc.tokens), func(t *testing.T) {
			prompt := m.Tokenizer.Encode(mlxReportPrompt(tc.blocks))
			h := sha256.New()
			for _, id := range prompt {
				if err := binary.Write(h, binary.LittleEndian, int32(id)); err != nil {
					t.Fatal(err)
				}
			}
			if len(prompt) != tc.tokens || fmt.Sprintf("%x", h.Sum(nil)) != tc.digest {
				t.Fatal("report tokenization differs from the reference")
			}
			want := tc.want
			dir := os.Getenv("GOAI_TEST_MLX_REPORT_DIR")
			// Capture the fixed history even if greedy generation later diverges.
			for _, forced := range []bool{true, false} {
				req := gpu.BatchRequest{Prompt: prompt, MaxNew: len(want)}
				draw := &mlxReportSampler{history: want}
				if forced {
					req.Sampler = draw
					draw.capture = dir != ""
				}
				stream, err := m.Engine.Submit(t.Context(), req)
				if err != nil {
					t.Fatal(err)
				}
				for i, id := range want {
					got, err := stream.Next(t.Context())
					if err != nil || got != id {
						t.Fatalf("forced=%t position %d: got %d, want %d, err %v", forced, i+1, got, id, err)
					}
				}
				if _, err := stream.Next(t.Context()); err != io.EOF {
					t.Fatalf("expected end of stream, got %v", err)
				}
				if draw.capture {
					draw.writeReport(t, dir, prompt)
				}
				if forced && !slices.Equal(draw.winners, want) {
					t.Fatalf("fixed-history winners %v, want %v", draw.winners, want)
				}
			}
		})
	}
}

type mlxReportSampler struct {
	history, winners []int
	capture          bool
	rows             [][]float32
}

// Export after the stream ends. The sampler runs on the scheduler goroutine.
func (s *mlxReportSampler) writeReport(t *testing.T, dir string, prompt []int) {
	t.Helper()
	path := filepath.Join(dir, fmt.Sprintf("report-%d", len(prompt)))
	if err := os.Mkdir(path, 0700); err != nil {
		t.Fatal(err)
	}
	f, err := os.Create(filepath.Join(path, "logits.f32"))
	if err != nil {
		t.Fatal(err)
	}
	for _, row := range s.rows {
		if len(row) != len(s.rows[0]) {
			f.Close()
			t.Fatal("inconsistent vocabulary size")
		}
		if err := binary.Write(f, binary.LittleEndian, row); err != nil {
			f.Close()
			t.Fatal(err)
		}
	}
	if err := f.Close(); err != nil {
		t.Fatal(err)
	}
	data, err := json.Marshal(map[string]any{"prompt": prompt, "history": s.history, "vocab": len(s.rows[0])})
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(path, "inputs.json"), data, 0600); err != nil {
		t.Fatal(err)
	}
}

func (s *mlxReportSampler) Sample(logits []float64) int { return s.SampleWithHistory(logits, nil) }

func (s *mlxReportSampler) SampleWithHistory(logits []float64, _ []int) int {
	best := 0
	for i, v := range logits {
		if math.IsNaN(v) || math.IsInf(v, 0) {
			best = -1
			break
		}
		if v > logits[best] {
			best = i
		}
	}
	if s.capture {
		row := make([]float32, len(logits))
		for i, v := range logits {
			row[i] = float32(v)
		}
		s.rows = append(s.rows, row)
	}
	id := s.history[len(s.winners)]
	s.winners = append(s.winners, best)
	return id
}

func TestMLXReportExport(t *testing.T) {
	// The second forced token differs from the observed winner.
	s := mlxReportSampler{history: []int{1, 1}, capture: true}
	logits := []float64{-2, 3}
	s.Sample(logits)
	logits[0] = 4
	s.Sample(logits)
	if !slices.Equal(s.winners, []int{1, 0}) {
		t.Fatal(s.winners)
	}
	dir := t.TempDir()
	s.writeReport(t, dir, []int{0})
	read := func(name string) []byte {
		b, err := os.ReadFile(filepath.Join(dir, "report-1", name))
		if err != nil {
			t.Fatal(err)
		}
		return b
	}
	var data struct {
		Prompt, History []int
		Vocab           int
	}
	if err := json.Unmarshal(read("inputs.json"), &data); err != nil {
		t.Fatal(err)
	}
	if data.Vocab != 2 || !slices.Equal(data.Prompt, []int{0}) || !slices.Equal(data.History, s.history) {
		t.Fatal(data)
	}
	raw := read("logits.f32")
	if len(raw) != 16 {
		t.Fatalf("got %d logit bytes", len(raw))
	}
	for i, want := range []float32{-2, 3, 4, 3} {
		if got := math.Float32frombits(binary.LittleEndian.Uint32(raw[4*i:])); got != want {
			t.Fatalf("logit %d: got %g want %g", i, got, want)
		}
	}
}
