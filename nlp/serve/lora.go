package serve

import (
	"encoding/json"
	"fmt"
	"net/http"
	"slices"
)

// Match the scale range the batched decoder accepts.
func validLoRAScale(scale float32) bool {
	return scale >= -100 && scale <= 100
}

// loraFromEntries returns one scale per loaded adapter: the listed ones set,
// every other adapter 0, as llama-server parses its "lora" lists.
func (s *server) loraFromEntries(entries []loraEntry) ([]float32, error) {
	scales := make([]float32, len(s.cfg.LoRA))
	for _, e := range entries {
		if e.ID < 0 || e.ID >= len(scales) {
			return nil, fmt.Errorf("invalid LoRA adapter id %d", e.ID)
		}
		if !validLoRAScale(e.Scale) {
			return nil, fmt.Errorf("LoRA adapter %d scale %g outside [-100, 100]", e.ID, e.Scale)
		}
		scales[e.ID] = e.Scale
	}
	return scales, nil
}

// requestLoRA returns a request's adapter scales: its own list, or the
// server-wide scales when it sends none. It is nil without adapters.
func (s *server) requestLoRA(entries []loraEntry) ([]float32, error) {
	if entries != nil {
		if len(s.cfg.LoRA) == 0 {
			return nil, fmt.Errorf("this server has no LoRA adapters")
		}
		return s.loraFromEntries(entries)
	}
	if len(s.cfg.LoRA) == 0 {
		return nil, nil
	}
	s.loraMu.Lock()
	defer s.loraMu.Unlock()
	return slices.Clone(s.loraScales), nil
}

type loraAdapterInfo struct {
	Name  string  `json:"name,omitempty"`
	ID    int     `json:"id"`
	Path  string  `json:"path"`
	Scale float32 `json:"scale"`
}

// listLoRA serves GET /lora-adapters: every adapter with its server-wide scale.
func (s *server) listLoRA(w http.ResponseWriter, _ *http.Request) {
	s.loraMu.Lock()
	out := make([]loraAdapterInfo, len(s.cfg.LoRA))
	for i, a := range s.cfg.LoRA {
		out[i] = loraAdapterInfo{Name: a.Name, ID: i, Path: a.Path, Scale: s.loraScales[i]}
	}
	s.loraMu.Unlock()
	writeJSON(w, http.StatusOK, out)
}

// setLoRA serves POST /lora-adapters: the listed adapters take the given
// server-wide scales and every other adapter 0, as in llama-server.
func (s *server) setLoRA(w http.ResponseWriter, r *http.Request) {
	var entries []loraEntry
	dec := json.NewDecoder(http.MaxBytesReader(w, r.Body, 1<<20))
	dec.DisallowUnknownFields()
	if err := dec.Decode(&entries); err != nil {
		writeError(w, http.StatusBadRequest, "invalid_request", "the body must be a list of {id, scale}")
		return
	}
	scales, err := s.loraFromEntries(entries)
	if err != nil {
		writeError(w, http.StatusBadRequest, "invalid_request", err.Error())
		return
	}
	s.loraMu.Lock()
	s.loraScales = scales
	s.loraMu.Unlock()
	writeJSON(w, http.StatusOK, map[string]bool{"success": true})
}
