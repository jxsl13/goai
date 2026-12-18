package main

import (
	"bytes"
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"log"
	"os"
	"sync"
	"time"
)

type logSettings struct {
	path                                         string
	disabled, jsonl, prefix, timestamps, verbose bool
	verbosity                                    int
}

func (c *logSettings) register(fs *flag.FlagSet) {
	fs.StringVar(&c.path, "log-file", "", "append server diagnostics to this file as well")
	fs.BoolVar(&c.disabled, "log-disable", false, "suppress server diagnostics")
	fs.BoolVar(&c.verbose, "verbose", false, "show all server diagnostics")
	fs.IntVar(&c.verbosity, "verbosity", 3, "show errors (1), warnings (2) or info (3), 0 for silent")
	for _, option := range []struct {
		name, help string
		dst        *bool
	}{
		{"log-jsonl", "write one JSON log record per line to stdout", &c.jsonl},
		{"log-prefix", "prefix plain log lines with their severity", &c.prefix},
		{"log-timestamps", "prefix plain log lines with elapsed time", &c.timestamps},
	} {
		fs.BoolVar(option.dst, option.name, false, option.help)
		fs.BoolFunc("no-"+option.name, "disable --"+option.name, func(value string) error {
			off, err := parseServerBool(value)
			if err == nil {
				*option.dst = !off
			}
			return err
		})
	}
}

// A router and all its children share one sink. Serialize the console
// and file writes together so concurrent messages keep the same order.
type serverLog struct {
	mu     sync.Mutex
	config logSettings
	start  time.Time
	out    io.Writer
}

func (c logSettings) open(stdout, stderr io.Writer) (*serverLog, *os.File, error) {
	l := &serverLog{config: c, start: time.Now(), out: stderr}
	if c.disabled {
		return l, nil, nil
	}
	if c.jsonl {
		l.out = stdout
	}
	if c.path == "" {
		return l, nil, nil
	}
	f, err := os.OpenFile(c.path, os.O_CREATE|os.O_WRONLY|os.O_APPEND, 0600)
	if err != nil {
		return nil, nil, fmt.Errorf("gollama: --log-file: %w", err)
	}
	l.out = io.MultiWriter(l.out, f)
	return l, f, nil
}

const (
	logError   = 1
	logWarning = 2
	logInfo    = 3
)

type levelWriter struct {
	log   *serverLog
	level int
}

func (w levelWriter) Write(p []byte) (int, error) { return w.log.write(w.level, p) }

func atLevel(out io.Writer, level int) io.Writer {
	if l, ok := out.(*serverLog); ok {
		return levelWriter{l, level}
	}
	return out
}

func (l *serverLog) httpErrors() *log.Logger {
	return log.New(levelWriter{l, logError}, "", 0)
}

func (l *serverLog) Write(p []byte) (int, error) {
	return l.write(logInfo, p)
}

func (l *serverLog) write(level int, p []byte) (int, error) {
	if l == nil {
		return os.Stderr.Write(p)
	}
	c := l.config
	if c.disabled || !c.verbose && level > c.verbosity {
		return len(p), nil
	}
	l.mu.Lock()
	defer l.mu.Unlock()
	if !c.jsonl && !c.prefix && !c.timestamps {
		return l.out.Write(p)
	}
	written := 0
	for line := range bytes.Lines(p) {
		us := time.Since(l.start).Microseconds()
		var err error
		if c.jsonl {
			err = json.NewEncoder(l.out).Encode(struct {
				Type    string `json:"type"`
				Time    int64  `json:"time"`
				Level   string `json:"level"`
				Message string `json:"msg"`
			}{"log", us, [...]string{"", "error", "warn", "info"}[level], string(line)})
		} else {
			var prefix []byte
			if c.timestamps {
				prefix = fmt.Appendf(prefix, "%d.%02d.%03d.%03d ", us/60000000, us/1000000%60, us/1000%1000, us%1000)
			}
			if c.prefix {
				prefix = append(prefix, " EWI"[level], ' ')
			}
			_, err = l.out.Write(append(prefix, line...))
		}
		if err != nil {
			return written, err
		}
		written += len(line)
	}
	return written, nil
}
