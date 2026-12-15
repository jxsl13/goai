package main

import (
	"fmt"
	"io"

	"github.com/jxsl13/goai/internal/checkpoint"
)

// listCachedModels prints the downloaded Hugging Face models in
// llama-server's --cache-list format.
func listCachedModels(w io.Writer, cache string) error {
	models, err := checkpoint.ListCached(cache)
	if err != nil {
		return fmt.Errorf("llama.go: list model cache: %w", err)
	}
	fmt.Fprintf(w, "number of models in cache: %d\n", len(models))
	for i, m := range models {
		fmt.Fprintf(w, "%4d. %s\n", i+1, m)
	}
	return nil
}
