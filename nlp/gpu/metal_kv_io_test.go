//go:build darwin && cgo

package gpu

import (
	"fmt"
	"math/rand/v2"
	"os"
	"sync"
	"syscall"
	"testing"
)

// BenchmarkKVArchiveRead estimates the I/O cost of a cold refresh
// for the 36-layer Qwen3 fixtures. Group the candidate blocks together
// to model favorable locality. No model data is written.
func BenchmarkKVArchiveRead(b *testing.B) {
	if os.Getenv("GOAI_TEST_KV_BUDGET_QWEN3") == "" {
		b.Skip("opt in to the temporary archive benchmark")
	}
	const (
		groups     = 36 * 8
		channels   = 128
		tokens     = 16
		box        = 2*channels + 4            // signed bounds, scale and padding
		block      = tokens * (2*channels + 8) // int8 K/V, two scales and position
		candidates = 48
		active     = 1024
	)
	f, err := os.CreateTemp(b.TempDir(), "archive")
	if err != nil {
		b.Fatal(err)
	}
	defer f.Close()
	if _, _, errno := syscall.Syscall(syscall.SYS_FCNTL, f.Fd(), syscall.F_NOCACHE, 1); errno != 0 {
		b.Fatal(errno)
	}
	size := func(n int) int { return (n-active)/tokens*box + candidates*block }
	buf := make([]byte, size(32768))
	rng := rand.NewChaCha8([32]byte{1})
	for range groups {
		if _, err := rng.Read(buf); err != nil {
			b.Fatal(err)
		}
		if _, err := f.Write(buf); err != nil {
			b.Fatal(err)
		}
	}
	if err := f.Sync(); err != nil {
		b.Fatal(err)
	}
	for _, n := range []int{4096, 16384, 32768} {
		for _, workers := range []int{1, 8} {
			b.Run(fmt.Sprintf("tokens=%d/workers=%d", n, workers), func(b *testing.B) {
				total := size(n)
				index := total - candidates*block
				scratch := make([]byte, workers*total)
				read := func(worker int) error {
					buf := scratch[worker*total:][:total]
					for g := worker; g < groups; g += workers {
						offset := int64(g * total)
						if _, err := f.ReadAt(buf[:index], offset); err != nil {
							return err
						}
						if _, err := f.ReadAt(buf[index:], offset+int64(index)); err != nil {
							return err
						}
					}
					return nil
				}
				b.SetBytes(int64(total * groups))
				errs := make([]error, workers)
				for b.Loop() {
					var wg sync.WaitGroup
					for i := 1; i < workers; i++ {
						wg.Go(func() { errs[i] = read(i) })
					}
					errs[0] = read(0)
					wg.Wait()
					for _, err := range errs {
						if err != nil {
							b.Fatal(err)
						}
					}
				}
			})
		}
	}
}
