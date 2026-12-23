package main

import (
	"encoding/json"
	"errors"
	"io"
	"os"
	"testing"

	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/nlp/gpu"
)

// BenchmarkForcedTokenReplay compares synchronized Metal continuation forwards.
// Each line of GOAI_CENSUS_ROWS must be a CENSUS JSON record from the same
// checkpoint. The grouped arm gets the locations and token IDs for free.
func BenchmarkForcedTokenReplay(b *testing.B) {
	path, rows := os.Getenv("GOAI_CENSUS_GGUF"), os.Getenv("GOAI_CENSUS_ROWS")
	if path == "" || rows == "" {
		b.Skip("set GOAI_CENSUS_GGUF and GOAI_CENSUS_ROWS")
	}
	f, err := os.Open(rows)
	if err != nil {
		b.Fatal(err)
	}
	defer f.Close()
	type trace struct {
		Input, IDs, Allowed []int
		EOS                 int
		Finish              string
	}
	var traces []trace
	dec := json.NewDecoder(f)
	for {
		var tr trace
		err := dec.Decode(&tr)
		if errors.Is(err, io.EOF) {
			break
		}
		if err != nil {
			b.Fatal(err)
		}
		if len(tr.Input) == 0 || len(tr.IDs) < 2 || len(tr.IDs) != len(tr.Allowed) || tr.Finish != "stop" || tr.IDs[len(tr.IDs)-1] != tr.EOS {
			b.Fatal("expected a complete trace ending in EOS")
		}
		traces = append(traces, tr)
	}
	if len(traces) == 0 {
		b.Fatal("no traces")
	}
	raw, err := gguf.OpenRawModel(path, gguf.LoadMmap)
	if err != nil {
		b.Fatal(err)
	}
	defer raw.Close()
	d, err := gpu.NewMetalFromGGUF(raw, 1024)
	if err != nil {
		b.Fatal(err)
	}
	defer d.Release()
	out := make([]float32, d.Vocab())
	for _, name := range []string{"single", "grouped"} {
		b.Run(name, func(b *testing.B) {
			// Prime both projection shapes before recording elapsed time.
			for n := -1; n < b.N; n++ {
				for _, tr := range traces {
					b.StopTimer()
					if err := d.StepNLastInto(tr.Input, 0, out); err != nil {
						b.Fatal(err)
					}
					if n >= 0 {
						b.StartTimer()
					}
					// The first output was chosen from the prompt. Feed the
					// remaining payload through the row that predicts EOS.
					for i := 0; i < len(tr.IDs)-1; {
						end := i + 1
						for name == "grouped" && end < len(tr.IDs)-1 && tr.Allowed[end] == 1 {
							end++
						}
						pos := len(tr.Input) + i
						if end == i+1 {
							err = d.StepInto(tr.IDs[i], pos, out)
						} else {
							err = d.StepNLastInto(tr.IDs[i:end], pos, out)
						}
						if err != nil {
							b.Fatal(err)
						}
						i = end
					}
				}
			}
		})
	}
}
