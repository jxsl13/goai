//go:build q8k && cgo && (arm64 || amd64) && (darwin || linux)

package goai

import _ "github.com/jxsl13/goai/backend/cpuq8k"
