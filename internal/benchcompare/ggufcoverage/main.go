// Command ggufcoverage measures download-weighted GGUF dispatch coverage.
package main

import (
	"context"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"net/http"
	"net/url"
	"os"
	"os/signal"
	"slices"
	"strconv"
	"strings"
	"time"
)

const hubModels = "https://huggingface.co/api/models"

type repository struct {
	ID           string `json:"id"`
	Downloads    int64  `json:"downloads"`
	Architecture string `json:"architecture,omitempty"`
}

type snapshot struct {
	CapturedAt time.Time    `json:"captured_at"`
	Source     string       `json:"source"`
	Models     []repository `json:"models"`
}

type coverage struct {
	Downloads int64   `json:"downloads"`
	Percent   float64 `json:"percent"`
}

type architecture struct {
	Name          string `json:"architecture"`
	Repos         int    `json:"repos"`
	Downloads     int64  `json:"downloads"`
	MetalDecoder  bool   `json:"metal_decoder"`
	MetalBatch    bool   `json:"metal_batched_decoder"`
	MetalEncoder  bool   `json:"metal_encoder"`
	AnyGoAI       bool   `json:"any_goai"`
	LlamaCPPKnown *bool  `json:"llama_cpp_known,omitempty"`
}

type report struct {
	Source               string         `json:"source"`
	CapturedAt           time.Time      `json:"captured_at"`
	GoAIRevision         string         `json:"goai_revision"`
	Repositories         int            `json:"repositories"`
	Downloads            int64          `json:"downloads"`
	MetalDecoder         coverage       `json:"metal_decoder"`
	MetalBatch           coverage       `json:"metal_batched_decoder"`
	MetalAny             coverage       `json:"metal_any"`
	AnyGoAI              coverage       `json:"any_goai"`
	LlamaCPPNames        *coverage      `json:"llama_cpp_architecture_names,omitempty"`
	LlamaCPPSourceSHA256 string         `json:"llama_cpp_source_sha256,omitempty"`
	ArchitectureGroups   []architecture `json:"architecture_groups"`
}

func main() {
	root := flag.String("repo", ".", "GoAI repository root")
	ref := flag.String("revision", "", "Git revision to score, empty for the working tree")
	input := flag.String("snapshot", "", "read a saved Hugging Face snapshot instead of fetching")
	output := flag.String("save-snapshot", "", "write the retrieved download snapshot as JSON")
	models := flag.Int("limit", 500, "ranked Hugging Face repositories to fetch")
	llama := flag.String("llama-arch", "", "optional llama.cpp src/llama-arch.cpp from a pinned release")
	flag.Parse()
	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt)
	defer stop()
	err := run(ctx, *root, *ref, *input, *output, *llama, *models)
	if err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
}

func run(ctx context.Context, root, ref, input, output, llama string, limit int) error {
	if limit < 1 {
		return errors.New("coverage limit must be positive")
	}
	var sample snapshot
	var err error
	if input == "" {
		sample, err = fetchSnapshot(ctx, &http.Client{Timeout: 45 * time.Second}, hubModels, limit)
	} else {
		var data []byte
		data, err = os.ReadFile(input)
		if err == nil {
			err = json.Unmarshal(data, &sample)
		}
	}
	if err != nil {
		return err
	}
	if err := sample.validate(); err != nil {
		return err
	}
	d, err := goaiDispatch(ctx, root, ref)
	if err != nil {
		return err
	}
	names, digest, err := llamaArchitectureNames(llama)
	if err != nil {
		return err
	}
	if output != "" {
		file, err := os.Create(output)
		if err != nil {
			return err
		}
		err = writeJSON(file, sample)
		if closeErr := file.Close(); err == nil {
			err = closeErr
		}
		if err != nil {
			return err
		}
	}
	return writeJSON(os.Stdout, score(sample, d, names, digest))
}

func writeJSON(w io.Writer, value any) error {
	enc := json.NewEncoder(w)
	enc.SetIndent("", "  ")
	return enc.Encode(value)
}

func (s snapshot) validate() error {
	if len(s.Models) == 0 || s.CapturedAt.IsZero() || s.Source == "" {
		return errors.New("missing snapshot source, capture time, or repositories")
	}
	ids := make(map[string]bool, len(s.Models))
	var previous int64
	for i, m := range s.Models {
		if m.ID == "" || m.Downloads < 0 || ids[m.ID] || (i > 0 && m.Downloads > previous) {
			return fmt.Errorf("invalid ranked repository at position %d", i+1)
		}
		ids[m.ID] = true
		previous = m.Downloads
	}
	return nil
}

func fetchSnapshot(ctx context.Context, client *http.Client, endpoint string, count int) (snapshot, error) {
	out := snapshot{Source: endpoint, CapturedAt: time.Now().UTC()}
	next, err := url.Parse(endpoint)
	if err != nil {
		return out, err
	}
	origin := next.Host
	q := next.Query()
	q.Set("filter", "gguf")
	q.Set("sort", "downloads")
	q.Set("direction", "-1")
	q.Set("limit", strconv.Itoa(min(count, 100)))
	q.Add("expand[]", "gguf")
	q.Add("expand[]", "downloads")
	next.RawQuery = q.Encode()
	for len(out.Models) < count {
		req, err := http.NewRequestWithContext(ctx, http.MethodGet, next.String(), nil)
		if err != nil {
			return out, err
		}
		resp, err := client.Do(req)
		if err != nil {
			return out, err
		}
		if resp.StatusCode != http.StatusOK {
			resp.Body.Close()
			return out, fmt.Errorf("Hugging Face model search: HTTP %d", resp.StatusCode)
		}
		var page []struct {
			ID        string `json:"id"`
			Downloads int64  `json:"downloads"`
			GGUF      struct {
				Architecture string `json:"architecture"`
			} `json:"gguf"`
		}
		err = json.NewDecoder(io.LimitReader(resp.Body, 32<<20)).Decode(&page)
		resp.Body.Close()
		if err != nil {
			return out, err
		}
		for _, model := range page[:min(len(page), count-len(out.Models))] {
			out.Models = append(out.Models, repository{model.ID, model.Downloads, model.GGUF.Architecture})
		}
		if len(out.Models) == count {
			break
		}
		cursor := nextLink(resp.Header.Values("Link"))
		if cursor == "" || len(page) == 0 {
			return out, fmt.Errorf("Hugging Face returned %d of %d repositories", len(out.Models), count)
		}
		next, err = next.Parse(cursor)
		if err != nil || next.Host != origin || next.Path != req.URL.Path || next.Scheme != req.URL.Scheme {
			return out, errors.New("invalid next page from Hugging Face")
		}
	}
	return out, nil
}

func nextLink(headers []string) string {
	for _, header := range headers {
		for item := range strings.SplitSeq(header, ",") {
			address, attrs, found := strings.Cut(strings.TrimSpace(item), ">")
			if found && strings.HasPrefix(address, "<") && strings.Contains(attrs, `rel="next"`) {
				return address[1:]
			}
		}
	}
	return ""
}

func score(s snapshot, d dispatch, llama map[string]bool, digest string) report {
	out := report{Source: s.Source, CapturedAt: s.CapturedAt, GoAIRevision: d.revision,
		Repositories: len(s.Models), LlamaCPPSourceSHA256: digest}
	if llama != nil {
		out.LlamaCPPNames = new(coverage)
	}
	counts := make(map[string]*architecture)
	for _, m := range s.Models {
		a := counts[m.Architecture]
		if a == nil {
			a = &architecture{
				Name: m.Architecture, MetalDecoder: d.metal[m.Architecture], MetalEncoder: d.encoder[m.Architecture],
				MetalBatch: d.batch[m.Architecture], AnyGoAI: d.any[m.Architecture],
			}
			if llama != nil {
				a.LlamaCPPKnown = new(llama[m.Architecture])
			}
			counts[m.Architecture] = a
		}
		a.Repos++
		a.Downloads += m.Downloads
		out.Downloads += m.Downloads
		if a.MetalDecoder {
			out.MetalDecoder.Downloads += m.Downloads
		}
		if a.MetalBatch {
			out.MetalBatch.Downloads += m.Downloads
		}
		if a.MetalDecoder || a.MetalEncoder {
			out.MetalAny.Downloads += m.Downloads
		}
		if a.AnyGoAI {
			out.AnyGoAI.Downloads += m.Downloads
		}
		if a.LlamaCPPKnown != nil && *a.LlamaCPPKnown {
			out.LlamaCPPNames.Downloads += m.Downloads
		}
	}
	for _, c := range []*coverage{&out.MetalDecoder, &out.MetalBatch, &out.MetalAny, &out.AnyGoAI, out.LlamaCPPNames} {
		if c != nil && out.Downloads > 0 {
			c.Percent = 100 * float64(c.Downloads) / float64(out.Downloads)
		}
	}
	for _, a := range counts {
		out.ArchitectureGroups = append(out.ArchitectureGroups, *a)
	}
	slices.SortFunc(out.ArchitectureGroups, func(a, b architecture) int {
		if a.Downloads > b.Downloads {
			return -1
		}
		if a.Downloads < b.Downloads {
			return 1
		}
		return strings.Compare(a.Name, b.Name)
	})
	return out
}
