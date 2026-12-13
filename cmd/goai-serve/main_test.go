package main

import (
	"os"
	"path/filepath"
	"testing"
)

func TestLoadChatTemplate(t *testing.T) {
	metadata := map[string]any{"tokenizer.chat_template": "unknown template"}
	unknown, err := loadChatTemplate(metadata, "")
	if err != nil || unknown != nil {
		t.Fatalf("unrecognized checkpoint template should leave chat disabled, got %v, %v", unknown, err)
	}
	template, err := loadChatTemplate(metadata, "deepseek")
	if err != nil || template.Family() != "deepseek" {
		t.Fatalf("family override: got %v, %v", template, err)
	}
	file := filepath.Join(t.TempDir(), "chat.jinja")
	if err := os.WriteFile(file, []byte(`{{ '<|im_start|>' + role }}`), 0o600); err != nil {
		t.Fatal(err)
	}
	template, err = loadChatTemplate(metadata, file)
	if err != nil || template.Family() != "chatml" {
		t.Fatalf("file override: got %v, %v", template, err)
	}
	if _, err := loadChatTemplate(metadata, "unknown"); err == nil {
		t.Fatal("unrecognized explicit family should fail at startup")
	}
}
