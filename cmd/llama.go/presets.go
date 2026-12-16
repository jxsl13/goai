package main

import (
	"flag"
	"strconv"
	"strings"
)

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
		[]string{"--hf-repo=" + repo, "--hf-file=" + file, "--port=8012", "--ubatch-size=1024", "--batch-size=1024", "--ctx-size=0"}}
}

// fimSpecPreset adds llama-server's Qwen2.5-Coder 0.5B draft. As in
// llama-server, it drafts only under --spec-type draft-simple; otherwise
// llama.go skips downloading it.
func fimSpecPreset(size, repo, file string) llamaServerPreset {
	p := fimPreset(size, repo, file)
	p.name, p.usage = "fim-qwen-"+size+"-spec", p.usage+" with a 0.5B draft model"
	p.args = append(p.args, "--spec-draft-hf=ggml-org/Qwen2.5-Coder-0.5B-Q8_0-GGUF")
	return p
}

func gptOSSPreset(size, file string) llamaServerPreset {
	args := []string{"--hf-repo=ggml-org/gpt-oss-" + size + "-GGUF"}
	if file != "" {
		args = append(args, "--hf-file="+file)
	}
	args = append(args, "--port=8013", "--ubatch-size=2048", "--batch-size=32768", "--parallel=2",
		"--ctx-size=262144", "--temp=1", "--top-p=1", "--top-k=0", "--min-p=0.01")
	return llamaServerPreset{"gpt-oss-" + size + "-default", "gpt-oss " + size + " on port 8013", args}
}

// visionGemmaPreset serves a Gemma 3 QAT model with its repository's
// projector (--mmproj-auto) on port 8014 and the model's full context.
func visionGemmaPreset(size, label string) llamaServerPreset {
	return llamaServerPreset{"vision-gemma-" + size + "-default", "Gemma 3 " + label + " QAT with image input on port 8014",
		[]string{"--hf-repo=ggml-org/gemma-3-" + size + "-it-qat-GGUF", "--port=8014", "--ctx-size=0"}}
}

var llamaServerPresets = []llamaServerPreset{
	fimPreset("1.5b", "ggml-org/Qwen2.5-Coder-1.5B-Q8_0-GGUF", "qwen2.5-coder-1.5b-q8_0.gguf"),
	fimPreset("3b", "ggml-org/Qwen2.5-Coder-3B-Q8_0-GGUF", "qwen2.5-coder-3b-q8_0.gguf"),
	fimPreset("7b", "ggml-org/Qwen2.5-Coder-7B-Q8_0-GGUF", "qwen2.5-coder-7b-q8_0.gguf"),
	fimSpecPreset("7b", "ggml-org/Qwen2.5-Coder-7B-Q8_0-GGUF", "qwen2.5-coder-7b-q8_0.gguf"),
	fimSpecPreset("14b", "ggml-org/Qwen2.5-Coder-14B-Q8_0-GGUF", "qwen2.5-coder-14b-q8_0.gguf"),
	fimPreset("30b", "ggml-org/Qwen3-Coder-30B-A3B-Instruct-Q8_0-GGUF", "qwen3-coder-30b-a3b-instruct-q8_0.gguf"),
	gptOSSPreset("20b", "gpt-oss-20b-mxfp4.gguf"),
	gptOSSPreset("120b", ""),
	{"spec-default", "n-gram speculative decoding", []string{"--spec-type=ngram-mod"}},
	visionGemmaPreset("4b", "4B"),
	visionGemmaPreset("12b", "12B"),
	{"embd-gemma-default", "EmbeddingGemma 300M embeddings on port 8011", []string{
		"--hf-repo=ggml-org/embeddinggemma-300M-qat-q4_0-GGUF", "--hf-file=embeddinggemma-300M-qat-Q4_0.gguf",
		"--port=8011", "--ubatch-size=2048", "--batch-size=2048", "--parallel=32", "--ctx-size=65536", "--embedding=true"}},
}

// Register presets as boolean flags so the parser distinguishes options
// from values and stops at --. Set records the expanded options as explicit
// flags, giving them the same precedence over the environment as user input.
func registerPresets(fs *flag.FlagSet) {
	for _, p := range llamaServerPresets {
		fs.BoolFunc(p.name, "llama-server preset: "+p.usage+" (sets "+strings.Join(p.args, " ")+")", func(value string) error {
			enabled, err := strconv.ParseBool(value)
			if err != nil || !enabled {
				return err
			}
			for _, arg := range p.args {
				name, v, _ := strings.Cut(strings.TrimPrefix(arg, "--"), "=")
				if err := fs.Set(name, v); err != nil {
					return err
				}
			}
			return nil
		})
	}
}
