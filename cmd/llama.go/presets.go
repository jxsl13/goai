package main

import "strings"

// llamaServerPreset is one of llama-server's model presets: the options it
// sets, which llama.go expands in place so that later options override them
// as in llama-server. Like llama-server they download the checkpoint when it
// is not cached. llama-server's --cache-reuse 256 and --jinja are left out:
// llama.go always reuses cached prefixes and renders templates itself.
type llamaServerPreset struct {
	name, usage string
	args        []string
}

func fimPreset(size, repo, file string) llamaServerPreset {
	return llamaServerPreset{"fim-qwen-" + size + "-default", "Qwen Coder " + size + " for /infill on port 8012",
		[]string{"--hf-repo", repo, "--hf-file", file, "--port", "8012", "--ubatch-size", "1024", "--batch-size", "1024", "--ctx-size", "0"}}
}

func gptOSSPreset(size string, file ...string) llamaServerPreset {
	args := []string{"--hf-repo", "ggml-org/gpt-oss-" + size + "-GGUF"}
	for _, f := range file {
		args = append(args, "--hf-file", f)
	}
	args = append(args, "--port", "8013", "--ubatch-size", "2048", "--batch-size", "32768", "--parallel", "2",
		"--ctx-size", "262144", "--temp", "1", "--top-p", "1", "--top-k", "0", "--min-p", "0.01")
	return llamaServerPreset{"gpt-oss-" + size + "-default", "gpt-oss " + size + " on port 8013", args}
}

var llamaServerPresets = []llamaServerPreset{
	{"embd-gemma-default", "EmbeddingGemma 300M embeddings on port 8011", []string{
		"--hf-repo", "ggml-org/embeddinggemma-300M-qat-q4_0-GGUF", "--hf-file", "embeddinggemma-300M-qat-Q4_0.gguf",
		"--port", "8011", "--ubatch-size", "2048", "--batch-size", "2048", "--parallel", "32", "--ctx-size", "65536", "--embedding"}},
	fimPreset("1.5b", "ggml-org/Qwen2.5-Coder-1.5B-Q8_0-GGUF", "qwen2.5-coder-1.5b-q8_0.gguf"),
	fimPreset("3b", "ggml-org/Qwen2.5-Coder-3B-Q8_0-GGUF", "qwen2.5-coder-3b-q8_0.gguf"),
	fimPreset("7b", "ggml-org/Qwen2.5-Coder-7B-Q8_0-GGUF", "qwen2.5-coder-7b-q8_0.gguf"),
	fimPreset("30b", "ggml-org/Qwen3-Coder-30B-A3B-Instruct-Q8_0-GGUF", "qwen3-coder-30b-a3b-instruct-q8_0.gguf"),
	gptOSSPreset("20b", "gpt-oss-20b-mxfp4.gguf"),
	gptOSSPreset("120b"),
	{"spec-default", "n-gram speculative decoding", []string{"--spec-type", "ngram-mod"}},
}

// expandPresets replaces each preset option with the options it sets.
func expandPresets(args []string) []string {
	out := make([]string, 0, len(args))
	for i, arg := range args {
		if arg == "--" {
			return append(out, args[i:]...)
		}
		name, dashed := strings.CutPrefix(arg, "--")
		if !dashed {
			name, dashed = strings.CutPrefix(arg, "-")
		}
		expanded := false
		for _, p := range llamaServerPresets {
			if dashed && name == p.name {
				out, expanded = append(out, p.args...), true
				break
			}
		}
		if !expanded {
			out = append(out, arg)
		}
	}
	return out
}
