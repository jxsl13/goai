package main

import (
	"io"
	"testing"
)

func TestDockerRepoOption(t *testing.T) {
	for _, tc := range []struct {
		args []string
		env  map[string]string
	}{
		{args: []string{"--docker-repo", "smollm2:135M-Q4_0"}},
		{args: []string{"-dr", "smollm2:135M-Q4_0"}},
		{env: map[string]string{"LLAMA_ARG_DOCKER_REPO": "smollm2:135M-Q4_0"}},
	} {
		cfg, err := parseSettings(tc.args, io.Discard, func(key string) (string, bool) {
			v, ok := tc.env[key]
			return v, ok
		})
		if err != nil || cfg.modelSource.Docker != "smollm2:135M-Q4_0" {
			t.Errorf("%v %v: %q, %v", tc.args, tc.env, cfg.modelSource.Docker, err)
		}
	}
	if _, err := parseSettings([]string{"-dr", "smollm2", "-hf", "a/b"}, io.Discard, func(string) (string, bool) { return "", false }); err == nil {
		t.Error("accepted --docker-repo with --hf-repo")
	}
	if _, err := parseSettings([]string{"-dr", "Bad/Name"}, io.Discard, func(string) (string, bool) { return "", false }); err == nil {
		t.Error("accepted an invalid Docker repository")
	}
}
