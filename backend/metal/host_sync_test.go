//go:build darwin && cgo

package metal_test

import (
	"errors"
	"testing"

	"github.com/jxsl13/goai/backend/gpudecode"
	"github.com/jxsl13/goai/backend/metal"
)

type hostSyncRecorder interface {
	gpudecode.Recorder
	HostSync(func() error) error
}

// TestRecorderHostSync checks that host work sees every earlier GPU result
// and that later GPU work sees the host's writes, for both recorder kinds and
// for Finish as well as Commit and Wait.
func TestRecorderHostSync(t *testing.T) {
	if !metal.Available() {
		t.Skip("no Metal device")
	}
	pool := (metal.Backend{}).NewDecodeRecorderPool()
	for _, tc := range []struct {
		name       string
		concurrent bool
		commit     bool
	}{
		{"serial finish", false, false},
		{"concurrent finish", true, false},
		{"concurrent commit", true, true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			x, err := (metal.Backend{}).NewDecodeBuffer([]float32{-1, 2, 3})
			if err != nil {
				t.Fatal(err)
			}
			defer x.Release()
			raw, err := pool(tc.concurrent)
			if err != nil {
				t.Fatal(err)
			}
			defer raw.Free()
			r := raw.(hostSyncRecorder)
			var seen [2][3]float32
			for step := range 2 {
				if err := r.Unary(x, x, gpudecode.UnaryReLU2); err != nil {
					t.Fatal(err)
				}
				if err := r.HostSync(func() error {
					v := seen[step][:]
					if err := x.DownloadF32(v); err != nil {
						return err
					}
					return x.UploadF32([]float32{v[0] + 1, v[1] + 1, v[2] + 1})
				}); err != nil {
					t.Fatal(err)
				}
			}
			if err := r.Unary(x, x, gpudecode.UnaryReLU2); err != nil {
				t.Fatal(err)
			}
			if tc.commit {
				err = errors.Join(r.Commit(), r.Wait())
			} else {
				err = r.Finish()
			}
			if err != nil {
				t.Fatal(err)
			}
			got := make([]float32, 3)
			if err := x.DownloadF32(got); err != nil {
				t.Fatal(err)
			}
			// relu² → [0 4 9], +1 → relu² → [1 25 100], +1 → relu² → [4 676 10201].
			if seen != [2][3]float32{{0, 4, 9}, {1, 25, 100}} || got[0] != 4 || got[1] != 676 || got[2] != 10201 {
				t.Fatalf("host saw %v, final %v", seen, got)
			}
		})
	}
}

// TestRecorderHostSyncError returns the host error and still ends the
// command buffer, and a recorder freed before submission does not hang.
func TestRecorderHostSyncError(t *testing.T) {
	if !metal.Available() {
		t.Skip("no Metal device")
	}
	x, err := (metal.Backend{}).NewDecodeBuffer([]float32{2})
	if err != nil {
		t.Fatal(err)
	}
	defer x.Release()
	pool := (metal.Backend{}).NewDecodeRecorderPool()
	raw, err := pool(true)
	if err != nil {
		t.Fatal(err)
	}
	r := raw.(hostSyncRecorder)
	want := errors.New("host failed")
	calls := 0
	for range 2 {
		if err := r.HostSync(func() error { calls++; return want }); err != nil {
			t.Fatal(err)
		}
		if err := r.Unary(x, x, gpudecode.UnaryReLU2); err != nil {
			t.Fatal(err)
		}
	}
	if err := r.Finish(); !errors.Is(err, want) {
		t.Fatalf("Finish = %v, want %v", err, want)
	}
	if calls != 1 {
		t.Fatalf("host ran %d times after its error, want 1", calls)
	}
	r.Free()

	raw, err = pool(true)
	if err != nil {
		t.Fatal(err)
	}
	r = raw.(hostSyncRecorder)
	if err := r.HostSync(func() error { return nil }); err != nil {
		t.Fatal(err)
	}
	r.Free()
	if err := r.HostSync(func() error { return nil }); err == nil {
		t.Fatal("HostSync on a freed recorder succeeded")
	}
}
