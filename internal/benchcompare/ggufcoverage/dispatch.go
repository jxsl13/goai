package main

import (
	"context"
	"crypto/sha256"
	"fmt"
	"go/ast"
	"go/parser"
	"go/token"
	"maps"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"strconv"
	"strings"
)

type dispatch struct {
	revision                   string
	metal, batch, encoder, any map[string]bool
}

func goaiDispatch(ctx context.Context, root, ref string) (dispatch, error) {
	lookup := ref
	if ref == "" {
		lookup = "HEAD"
	}
	cmd := exec.CommandContext(ctx, "git", "-C", root, "rev-parse", "--verify", "--end-of-options", lookup+"^{commit}")
	data, err := cmd.Output()
	if err != nil {
		return dispatch{}, fmt.Errorf("resolve GoAI revision %q: %w", lookup, err)
	}
	d := dispatch{revision: strings.TrimSpace(string(data)), any: make(map[string]bool)}
	if ref == "" {
		d.revision += " (working tree)"
	}
	tables := make(map[string]ast.Expr)
	for _, path := range []string{"nlp/gpu/gguf_dispatch.go", "nlp/quant_gguf_dispatch.go"} {
		var source []byte
		var err error
		if ref == "" {
			source, err = os.ReadFile(filepath.Join(root, path))
		} else {
			source, err = exec.CommandContext(ctx, "git", "-C", root, "show", d.revision+":"+path).Output()
		}
		if err != nil {
			return dispatch{}, fmt.Errorf("read dispatch source %s: %w", path, err)
		}
		file, err := parser.ParseFile(token.NewFileSet(), path, source, parser.SkipObjectResolution)
		if err != nil {
			return dispatch{}, err
		}
		for _, declaration := range file.Decls {
			gen, ok := declaration.(*ast.GenDecl)
			if !ok || gen.Tok != token.VAR {
				continue
			}
			for _, spec := range gen.Specs {
				value := spec.(*ast.ValueSpec)
				if len(value.Names) == 1 && len(value.Values) == 1 {
					tables[value.Names[0].Name] = value.Values[0]
				}
			}
		}
	}
	d.metal = tableKeys(tables, "metalGGUFDecoders")
	d.batch = tableKeys(tables, "batchedMetalGGUFDecoders")
	d.encoder = tableKeys(tables, "metalGGUFEncoders")
	cpu := tableKeys(tables, "quantGGUFDecoders")
	if len(d.metal) == 0 || len(cpu) == 0 {
		return dispatch{}, fmt.Errorf("expected Metal and CPU architecture dispatch tables at %s", d.revision)
	}
	for _, set := range []map[string]bool{d.metal, d.batch, d.encoder, cpu, tableKeys(tables, "vulkanGGUFDecoders"), tableKeys(tables, "denseGPUDecoders")} {
		maps.Copy(d.any, set)
	}
	return d, nil
}

// tableKeys includes literal maps and tables incorporated by a range loop,
// as used by the dense loader registrations.
func tableKeys(tables map[string]ast.Expr, name string) map[string]bool {
	keys, visited := make(map[string]bool), make(map[string]bool)
	var read func(string)
	read = func(name string) {
		expr, ok := tables[name]
		if !ok || visited[name] {
			return
		}
		visited[name] = true
		ast.Inspect(expr, func(node ast.Node) bool {
			switch n := node.(type) {
			case *ast.CompositeLit:
				if _, ok := n.Type.(*ast.MapType); !ok {
					return true
				}
				for _, item := range n.Elts {
					entry, ok := item.(*ast.KeyValueExpr)
					if !ok {
						continue
					}
					if key, ok := entry.Key.(*ast.BasicLit); ok && key.Kind == token.STRING {
						if arch, err := strconv.Unquote(key.Value); err == nil {
							keys[arch] = true
						}
					}
				}
			case *ast.RangeStmt:
				if input, ok := n.X.(*ast.Ident); ok {
					read(input.Name)
				}
			}
			return true
		})
	}
	read(name)
	return keys
}

var llamaName = regexp.MustCompile(`\{\s*LLM_ARCH_\w+,\s*"([^"]+)"\s*\}`)

func llamaArchitectureNames(path string) (map[string]bool, string, error) {
	if path == "" {
		return nil, "", nil
	}
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, "", err
	}
	_, tail, ok := strings.Cut(string(data), "LLM_ARCH_NAMES = {")
	body, _, ended := strings.Cut(tail, "};")
	if !ok || !ended {
		return nil, "", fmt.Errorf("llama.cpp architecture table missing in %s", path)
	}
	out := make(map[string]bool)
	for _, row := range llamaName.FindAllStringSubmatch(body, -1) {
		out[row[1]] = true
	}
	if !out["llama"] {
		return nil, "", fmt.Errorf("could not read llama.cpp architecture names in %s", path)
	}
	return out, fmt.Sprintf("%x", sha256.Sum256(data)), nil
}
