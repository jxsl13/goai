//go:build !darwin

package gguf

import "os"

func disableFileCache(*os.File) {}
