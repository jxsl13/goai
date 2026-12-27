package main

import (
	"flag"
	"fmt"
	"strings"
)

// bashCompletion returns a bash completion script for gollama, in the
// shape of llama-server's --completion-bash: every accepted option, files
// for the options that take one, and the option list otherwise. Refused
// llama-server options are left out. Aliases keep llama-server's single
// dash when they are short words; other options are written with two.
func bashCompletion(fs *flag.FlagSet) string {
	// llama-server's spellings that the short-word rule gets wrong;
	// TestBashCompletionSpellings checks them against its help.
	singleDash, doubleDash := map[string]bool{"no-kvu": true, "no-ag": true}, map[string]bool{"webui": true, "ple": true}
	refused, alias := map[string]bool{}, map[string]bool{}
	for _, c := range llamaServerCompat {
		for i, name := range c.names {
			refused[name] = c.action == compatReject
			alias[name] = i > 0
		}
	}
	var opts []string
	fs.VisitAll(func(f *flag.Flag) {
		switch {
		case refused[f.Name] && strings.HasPrefix(f.Usage, "llama-server compatibility"):
		case singleDash[f.Name] || (alias[f.Name] || strings.HasPrefix(f.Usage, "alias for --")) && len(f.Name) <= 5 && !strings.Contains(f.Name, "-") && !doubleDash[f.Name]:
			opts = append(opts, "-"+f.Name)
		default:
			opts = append(opts, "--"+f.Name)
		}
	})
	files := func(flags, pattern string) string {
		return fmt.Sprintf(`        %s)
            while IFS= read -r match; do
                COMPREPLY+=("$match")
            done < <(compgen -f -X '!%s' -- "$cur"; compgen -d -- "$cur")
            if type compopt >/dev/null 2>&1; then
                compopt -o filenames 2>/dev/null || true
            fi
            return 0
            ;;
`, flags, pattern)
	}
	var b strings.Builder
	b.WriteString("_gollama_completions() {\n")
	b.WriteString("    local cur prev opts match\n")
	b.WriteString("    COMPREPLY=()\n")
	b.WriteString("    cur=\"${COMP_WORDS[COMP_CWORD]}\"\n")
	b.WriteString("    prev=\"${COMP_WORDS[COMP_CWORD-1]}\"\n\n")
	fmt.Fprintf(&b, "    opts=\"%s\"\n\n", strings.Join(opts, " "))
	b.WriteString("    case \"$prev\" in\n")
	b.WriteString(files("--model|-m|--lora|--lora-scaled", "*.gguf"))
	b.WriteString(files("--grammar-file", "*.gbnf"))
	b.WriteString(files("--json-schema-file|-jf", "*.json"))
	b.WriteString(files("--api-key-file", "*"))
	b.WriteString("        *)\n            COMPREPLY=( $(compgen -W \"${opts}\" -- \"$cur\") )\n            return 0\n            ;;\n")
	b.WriteString("    esac\n")
	b.WriteString("}\n\n")
	b.WriteString("complete -F _gollama_completions gollama\n")
	return b.String()
}
