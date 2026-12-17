package main

import (
	"io"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestChatTemplateFileAndJinja(t *testing.T) {
	jinja := "{% for message in messages %}{{'<|im_start|>' + message['role'] + '\\n' + message['content'] + '<|im_end|>\\n'}}{% endfor %}"
	dir := t.TempDir()
	file := filepath.Join(dir, "chatml.jinja")
	if err := os.WriteFile(file, []byte(jinja), 0o644); err != nil {
		t.Fatal(err)
	}
	for _, c := range []struct {
		args []string
		env  map[string]string
	}{
		{args: []string{"--chat-template-file", file}},
		{env: map[string]string{"LLAMA_ARG_CHAT_TEMPLATE_FILE": file}},
		{args: []string{"--chat-template", jinja}},
		{env: map[string]string{"LLAMA_ARG_CHAT_TEMPLATE": jinja}},
	} {
		cfg, err := parseSettings(append([]string{"-m", "fixture.gguf"}, c.args...), io.Discard, func(name string) (string, bool) {
			v, ok := c.env[name]
			return v, ok
		})
		if err != nil || len(cfg.compatNotes) != 0 {
			t.Fatalf("%v %v: %v, notes %q", c.args, c.env, err, cfg.compatNotes)
		}
		template, err := chatTemplateOverride(cfg.chatTemplate)
		if err != nil || template.Family() != "chatml" {
			t.Fatalf("%v %v: template %v, %v", c.args, c.env, template, err)
		}
	}
	if template, err := chatTemplateOverride("llama3"); err != nil || template.Family() != "llama3" {
		t.Fatalf("family name: %v, %v", template, err)
	}
	plain := filepath.Join(dir, "plain.txt")
	if err := os.WriteFile(plain, []byte("chatml"), 0o644); err != nil {
		t.Fatal(err)
	}
	for _, c := range []struct {
		args []string
		want string
	}{
		{[]string{"--chat-template-file", file, "--chat-template", "chatml"}, "only one"},
		{[]string{"--chat-template-file", filepath.Join(dir, "missing.jinja")}, "missing.jinja"}, // the OS wording differs on Windows
		{[]string{"--chat-template-file", plain}, "not a Jinja template"},
	} {
		if _, err := parseSettings(append([]string{"-m", "fixture.gguf"}, c.args...), io.Discard, noEnvironment); err == nil || !strings.Contains(err.Error(), c.want) {
			t.Errorf("%v: %v, want %q", c.args, err, c.want)
		}
	}
	if _, err := chatTemplateOverride("{{ unknown_markers }}"); err == nil || strings.Contains(err.Error(), "unknown_markers") {
		t.Errorf("unrecognized Jinja: %v", err)
	}
}
