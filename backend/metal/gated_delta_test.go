//go:build darwin && cgo

package metal

import (
	"math"
	"math/rand/v2"
	"slices"
	"testing"
)

func TestGatedDelta128Chunks(t *testing.T) {
	if !Available() {
		t.Skip("Metal unavailable")
	}
	const tokens, keys, heads, width = 7, 3, 6, 128
	makeValues := func(n, seed int) []float32 {
		x := make([]float32, n)
		for i := range x {
			x[i] = float32(math.Sin(float64(1+seed*i))) / 16
		}
		return x
	}
	q, k := makeValues(tokens*keys*width, 3), makeValues(tokens*keys*width, 7)
	v, state := makeValues(tokens*heads*width, 5), makeValues(heads*width*width, 11)
	g, b := makeValues(tokens*heads, 13), makeValues(tokens*heads, 17)
	for i := range g {
		g[i] += 0.8
		b[i] += 0.5
	}
	upload := func(x []float32) *DeviceBuffer {
		buf, err := NewDeviceBufferF32(x)
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(buf.Release)
		return buf
	}
	qb, kb, vb, gb, bb, sb, ob := upload(q), upload(k), upload(v), upload(g), upload(b), upload(state), upload(make([]float32, len(v)))
	r, err := NewConcurrentRecorder()
	if err != nil {
		t.Fatal(err)
	}
	defer r.Free()
	if err := r.GatedDelta128(qb, kb, vb, gb, bb, sb, ob, 0, 3, keys, heads); err != nil {
		t.Fatal(err)
	}
	if err := r.Barrier(); err != nil {
		t.Fatal(err)
	}
	if err := r.GatedDelta128(qb, kb, vb, gb, bb, sb, ob, 3, tokens-3, keys, heads); err != nil {
		t.Fatal(err)
	}
	if err := r.Finish(); err != nil {
		t.Fatal(err)
	}
	want := make([]float32, len(v))
	for tkn := range tokens {
		for h := range heads {
			pos := tkn*heads + h
			qoff := (tkn*keys + h%keys) * width
			for j := range width {
				row := state[(h*width+j)*width : (h*width+j+1)*width]
				var pred float64
				for i := range row {
					row[i] *= g[pos]
					pred += float64(row[i]) * float64(k[qoff+i])
				}
				delta := (v[pos*width+j] - float32(pred)) * b[pos]
				var sum float64
				for i := range row {
					row[i] += k[qoff+i] * delta
					sum += float64(row[i]) * float64(q[qoff+i])
				}
				want[pos*width+j] = float32(sum)
			}
		}
	}
	for _, tc := range []struct {
		name string
		buf  *DeviceBuffer
		want []float32
	}{{"output", ob, want}, {"state", sb, state}} {
		got := make([]float32, len(tc.want))
		if err := tc.buf.DownloadF32(got); err != nil {
			t.Fatal(err)
		}
		for i, y := range tc.want {
			if !(math.Abs(float64(got[i]-y)) < 1e-6) {
				t.Fatalf("%s[%d]=%g want %g", tc.name, i, got[i], y)
			}
		}
	}
}

func TestGatedDelta128Validation(t *testing.T) {
	if !Available() {
		t.Skip("Metal unavailable")
	}
	r, err := NewRecorder()
	if err != nil {
		t.Fatal(err)
	}
	defer r.Free()
	dst, err := NewDeviceBufferF32(make([]float32, 128*128))
	if err != nil {
		t.Fatal(err)
	}
	defer dst.Release()
	input, err := NewDeviceBufferF32(make([]float32, 128))
	if err != nil {
		t.Fatal(err)
	}
	defer input.Release()
	result, err := NewDeviceBufferF32(make([]float32, 128))
	if err != nil {
		t.Fatal(err)
	}
	defer result.Release()
	for _, tc := range [][4]int{{0, 0, 1, 1}, {-1, 1, 1, 1}, {0, 1, 0, 1}, {0, 1, 2, 3}, {math.MaxInt, 1, 1, 1}, {0, math.MaxInt, 1, 1}, {0, 1, 1, math.MaxInt}, {1, 1, 1, 1}} {
		if r.GatedDelta128(input, input, input, input, input, dst, result, tc[0], tc[1], tc[2], tc[3]) == nil {
			t.Fatalf("accepted dimensions %v", tc)
		}
	}
	if r.GatedDelta128(input, input, input, input, input, dst, dst, 0, 1, 1, 1) == nil {
		t.Fatal("accepted aliased state and output")
	}
	if r.GatedDelta128(input, input, input, input, input, input, dst, 0, 1, 1, 1) == nil {
		t.Fatal("accepted undersized state")
	}
}

func TestGatedDelta128HostDeviceHandoff(t *testing.T) {
	if !Available() {
		t.Skip("no Metal device")
	}
	const steps, keys, heads, width = 5, 2, 4, 128
	makeData := func(n, seed int) []float32 {
		data := make([]float32, n+1)[1:]
		for i := range data {
			data[i] = float32(math.Sin(float64(i*seed+1))) * 0.125
		}
		return data
	}
	upload := func(x []float32) *DeviceBuffer {
		b, err := NewDeviceBufferF32(x)
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(b.Release)
		return b
	}
	q, k := makeData(steps*keys*width, 2), makeData(steps*keys*width, 3)
	v, g, b := makeData(steps*heads*width, 5), makeData(steps*heads, 7), makeData(steps*heads, 11)
	for i := range g {
		g[i] += 0.9
		b[i] += 0.5
	}
	qb, kb, vb, gb, bb := upload(q), upload(k), upload(v), upload(g), upload(b)
	initial := makeData(heads*width*width, 13)
	reference, state := upload(initial), upload(initial)
	outputs := upload(make([]float32, len(v)))
	record := func(s *DeviceBuffer, start, count int) {
		r, err := NewRecorder()
		if err != nil {
			t.Fatal(err)
		}
		defer r.Free()
		if err = r.GatedDelta128(qb, kb, vb, gb, bb, s, outputs, start, count, keys, heads); err != nil {
			t.Fatal(err)
		}
		if err = r.Finish(); err != nil {
			t.Fatal(err)
		}
	}
	record(reference, 0, steps)
	want := make([]float32, len(v))
	if err := outputs.DownloadF32(want); err != nil {
		t.Fatal(err)
	}
	got := make([]float32, len(v))
	if err := outputs.UploadF32(got); err != nil {
		t.Fatal(err)
	}
	for step := range steps {
		i, j := step*keys*width, step*heads*width
		if step%2 == 0 {
			err := state.StepGatedDelta128(got[j:j+heads*width], q[i:i+keys*width], k[i:i+keys*width], v[j:j+heads*width], g[step*heads:(step+1)*heads], b[step*heads:(step+1)*heads])
			if err != nil {
				t.Fatal(err)
			}
		} else {
			record(state, step, 1)
			tmp := make([]float32, j+heads*width)
			if err := outputs.DownloadF32(tmp); err != nil {
				t.Fatal(err)
			}
			copy(got[j:], tmp[j:])
		}
	}
	closeEnough := func(got, want []float32) {
		t.Helper()
		for i, x := range got {
			if !(math.Abs(float64(x-want[i])) <= 1e-6) {
				t.Fatalf("value %d: got %g, want %g", i, x, want[i])
			}
		}
	}
	closeEnough(got, want)
	a, z := make([]float32, len(initial)), make([]float32, len(initial))
	if err := reference.DownloadF32(a); err != nil {
		t.Fatal(err)
	}
	if err := state.DownloadF32(z); err != nil {
		t.Fatal(err)
	}
	closeEnough(z, a)
	if err := state.StepGatedDelta128(nil, q, k, v, g, b); err == nil {
		t.Fatal("accepted inconsistent head dimensions")
	}
	state.Release()
	if err := state.StepGatedDelta128(got[:heads*width], q[:keys*width], k[:keys*width], v[:heads*width], g[:heads], b[:heads]); err == nil {
		t.Fatal("accepted released state")
	}
}

func BenchmarkGatedDelta128SingleToken(b *testing.B) {
	if !Available() {
		b.Skip("no Metal device")
	}
	const keys, heads, width = 16, 32, 128
	q, k := make([]float32, keys*width), make([]float32, keys*width)
	v, dst := make([]float32, heads*width), make([]float32, heads*width)
	decay, beta := make([]float32, heads), make([]float32, heads)
	for i := range q {
		q[i] = float32(i%17-8) / 128
		k[i] = float32(i%13-6) / 128
	}
	for i := range v {
		v[i] = float32(i%23-11) / 16
	}
	for i := range decay {
		decay[i] = 0.9
		beta[i] = 0.5
	}
	buffer := func(x []float32) *DeviceBuffer {
		v, err := NewDeviceBufferF32(x)
		if err != nil {
			b.Fatal(err)
		}
		b.Cleanup(v.Release)
		return v
	}
	stateData := make([]float32, heads*width*width)
	hostState, gpuState := buffer(stateData), buffer(stateData)
	qb, kb, vb, gb, bb, ob := buffer(q), buffer(k), buffer(v), buffer(decay), buffer(beta), buffer(dst)
	b.Run("host", func(b *testing.B) {
		for b.Loop() {
			if err := hostState.StepGatedDelta128(dst, q, k, v, decay, beta); err != nil {
				b.Fatal(err)
			}
		}
	})
	child := buffer(stateData)
	b.Run("host_branch_copy", func(b *testing.B) {
		for b.Loop() {
			if err := hostState.DownloadF32(stateData); err != nil {
				b.Fatal(err)
			}
			if err := child.UploadF32(stateData); err != nil {
				b.Fatal(err)
			}
			if err := child.StepGatedDelta128(dst, q, k, v, decay, beta); err != nil {
				b.Fatal(err)
			}
		}
	})
	b.Run("host_branch_into", func(b *testing.B) {
		for b.Loop() {
			if err := hostState.StepGatedDelta128Into(child, dst, q, k, v, decay, beta); err != nil {
				b.Fatal(err)
			}
		}
	})
	b.Run("gpu_resident", func(b *testing.B) {
		for b.Loop() {
			r, err := NewRecorder()
			if err != nil {
				b.Fatal(err)
			}
			err = r.GatedDelta128(qb, kb, vb, gb, bb, gpuState, ob, 0, 1, keys, heads)
			if err == nil {
				err = r.Finish()
			}
			r.Free()
			if err != nil {
				b.Fatal(err)
			}
		}
	})
}

func TestGatedDelta128PreservesSpeculativeParent(t *testing.T) {
	if !Available() {
		t.Skip("no Metal device")
	}
	const width, heads = 128, 2
	input := make([]float32, heads*width*width)
	for i := range input {
		input[i] = float32(i%19-9) / 128
	}
	upload := func(x []float32) *DeviceBuffer {
		buf, err := NewDeviceBufferF32(x)
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(buf.Release)
		return buf
	}
	parent, child, reference := upload(input), upload(make([]float32, len(input))), upload(input)
	q, k := input[:width], input[width:2*width]
	v := input[2*width : (2+heads)*width]
	g, b := []float32{0.87, 0.96}, []float32{0.5, 0.25}
	got, want := make([]float32, len(v)), make([]float32, len(v))
	if err := parent.StepGatedDelta128Into(child, got, q, k, v, g, b); err != nil {
		t.Fatal(err)
	}
	if err := reference.StepGatedDelta128(want, q, k, v, g, b); err != nil {
		t.Fatal(err)
	}
	compare := func(got, want []float32) {
		t.Helper()
		for i, x := range got {
			if math.Float32bits(x) != math.Float32bits(want[i]) {
				t.Fatalf("value %d: got %g, want %g", i, x, want[i])
			}
		}
	}
	compare(got, want)
	read := func(b *DeviceBuffer) []float32 {
		dst := make([]float32, len(input))
		if err := b.DownloadF32(dst); err != nil {
			t.Fatal(err)
		}
		return dst
	}
	compare(read(parent), input)
	compare(read(child), read(reference))
	if err := child.StepGatedDelta128Into(parent, got, q, k, v, g, b); err != nil {
		t.Fatal(err)
	}
	if err := reference.StepGatedDelta128(want, q, k, v, g, b); err != nil {
		t.Fatal(err)
	}
	compare(got, want)
	compare(read(parent), read(reference))
	if err := parent.StepGatedDelta128Into(nil, got, q, k, v, g, b); err == nil {
		t.Fatal("accepted missing destination state")
	}
}

func TestGatedDeltaPair128RetainsBothSpeculativeStates(t *testing.T) {
	if !Available() {
		t.Skip("no Metal device")
	}
	// Twenty-one heads exercise uneven partitions in both host paths.
	const width, keyHeads, heads = 128, 7, 21
	rng := rand.New(rand.NewPCG(337, 73))
	values := func(n int, center, radius float32) []float32 {
		x := make([]float32, n)
		for i := range x {
			x[i] = center + radius*(2*rng.Float32()-1)
		}
		return x
	}
	initial := values(heads*width*width, 0, 0.03)
	upload := func(data []float32) *DeviceBuffer {
		t.Helper()
		b, err := NewDeviceBufferF32(data)
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(b.Release)
		return b
	}
	same := func(name string, got, want []float32) {
		t.Helper()
		for i, v := range got {
			if math.Float32bits(v) != math.Float32bits(want[i]) {
				t.Fatalf("%s[%d] = %08x, want %08x", name, i, math.Float32bits(v), math.Float32bits(want[i]))
			}
		}
	}
	read := func(b *DeviceBuffer) []float32 {
		t.Helper()
		x := make([]float32, len(initial))
		if err := b.DownloadF32(x); err != nil {
			t.Fatal(err)
		}
		return x
	}
	first, second := upload(initial), upload(initial)
	refFirst, refSecond := upload(initial), upload(initial)
	// Alternate rejection and acceptance so both state checkpoints are consumed.
	for step, workers := range []int{1, 4, 8, 2} {
		q, k := values(2*keyHeads*width, 0, .1), values(2*keyHeads*width, 0, .1)
		v := values(2*heads*width, 0, .9)
		decay, beta := values(2*heads, .7, .25), values(2*heads, .4, .32)
		got, want := make([]float32, len(v)), make([]float32, len(v))
		kh, vh := keyHeads*width, heads*width
		if err := refFirst.StepGatedDelta128(want[:vh], q[:kh], k[:kh], v[:vh], decay[:heads], beta[:heads]); err != nil {
			t.Fatal(err)
		}
		if err := refFirst.StepGatedDelta128Into(refSecond, want[vh:], q[kh:], k[kh:], v[vh:], decay[heads:], beta[heads:]); err != nil {
			t.Fatal(err)
		}
		if err := first.StepGatedDeltaPair128(second, got, q, k, v, decay, beta, workers); err != nil {
			t.Fatal(err)
		}
		same("readout", got, want)
		same("first state", read(first), read(refFirst))
		same("second state", read(second), read(refSecond))
		if step == 0 {
			if first.StepGatedDeltaPair128(first, got, q, k, v, decay, beta, 1) == nil {
				t.Fatal("accepted aliased state")
			}
			if first.StepGatedDeltaPair128(nil, got, q, k, v, decay, beta, 1) == nil {
				t.Fatal("accepted missing destination")
			}
			if first.StepGatedDeltaPair128(second, got[:vh], q, k, v, decay, beta, 1) == nil {
				t.Fatal("accepted short output")
			}
			if first.StepGatedDeltaPair128(second, got, q, k, v, decay, beta, 0) == nil {
				t.Fatal("accepted zero workers")
			}
		}
		if step%2 == 1 {
			first, second = second, first
			refFirst, refSecond = refSecond, refFirst
		}
	}
}

func TestRecorderGatedDeltaPair128RetainsParentAndCheckpoints(t *testing.T) {
	if !Available() {
		t.Skip("no Metal device")
	}
	const width, keyHeads, heads, start, tokens = 128, 3, 6, 1, 4
	rng := rand.New(rand.NewPCG(337, 75))
	values := func(n int, scale float32) []float32 {
		x := make([]float32, n)
		for i := range x {
			x[i] = scale * (2*rng.Float32() - 1)
		}
		return x
	}
	check := func(err error) {
		t.Helper()
		if err != nil {
			t.Fatal(err)
		}
	}
	upload := func(data []float32) *DeviceBuffer {
		t.Helper()
		b, err := NewDeviceBufferF32(data)
		check(err)
		t.Cleanup(b.Release)
		return b
	}
	read := func(b *DeviceBuffer, count int) []float32 {
		t.Helper()
		data := make([]float32, count)
		check(b.DownloadF32(data))
		return data
	}
	initial := values(heads*width*width, 0.03)
	q := upload(values(tokens*keyHeads*width, .1))
	k := upload(values(tokens*keyHeads*width, .1))
	v := upload(values(tokens*heads*width, .9))
	decay, beta := values(tokens*heads, .2), values(tokens*heads, .25)
	for i := range decay {
		decay[i] += .75
		beta[i] += .5
	}
	g, b := upload(decay), upload(beta)
	parent, first, next := upload(initial), upload(initial), upload(initial)
	splitFirst, splitNext := upload(initial), upload(initial)
	output := values(tokens*heads*width, 1)
	out, splitOut := upload(output), upload(output)

	r, err := NewRecorder()
	check(err)
	defer r.Free()
	if err := r.GatedDeltaPair128(q, k, v, g, b, parent, first, first, out, start, keyHeads, heads); err == nil {
		t.Fatal("accepted aliased checkpoint buffers")
	}
	if err := r.GatedDeltaPair128(q, k, v, g, b, parent, first, next, out, tokens-1, keyHeads, heads); err == nil {
		t.Fatal("accepted pair extending past buffers")
	}
	check(r.GatedDeltaPair128(q, k, v, g, b, parent, first, next, out, start, keyHeads, heads))
	check(r.GatedDelta128(q, k, v, g, b, splitFirst, splitOut, start, 1, keyHeads, heads))
	check(r.Blit(splitFirst, 0, splitNext, 0, len(initial)))
	check(r.GatedDelta128(q, k, v, g, b, splitNext, splitOut, start+1, 1, keyHeads, heads))
	check(r.Finish())
	if !slices.Equal(read(parent, len(initial)), initial) {
		t.Fatal("pair modified its parent state")
	}
	if !slices.Equal(read(first, len(initial)), read(splitFirst, len(initial))) {
		t.Fatal("first checkpoint differs from one recorded step")
	}
	if !slices.Equal(read(next, len(initial)), read(splitNext, len(initial))) {
		t.Fatal("second checkpoint differs from two recorded steps")
	}
	if !slices.Equal(read(out, len(output)), read(splitOut, len(output))) {
		t.Fatal("pair output differs from two recorded steps")
	}
}

func TestPrepareGatedDelta128(t *testing.T) {
	if !Available() {
		t.Skip("no Metal device")
	}
	const width, keyHeads, heads, tokens = 128, 3, 6, 4
	const keyWidth, valueWidth = keyHeads * width, heads * width
	const channels, stride = 2*keyWidth + valueWidth, 2*keyWidth + 2*valueWidth
	values := func(n, seed int) []float32 {
		x := make([]float32, n)
		for i := range x {
			x[i] = float32(math.Sin(float64(1+seed*i))) / 2
		}
		return x
	}
	for _, tc := range []struct {
		name string
		taps int
	}{{"single tap", 1}, {"one history row", 2}, {"history and stride", 4}, {"long history", 7}} {
		t.Run(tc.name, func(t *testing.T) {
			check := func(err error) {
				t.Helper()
				if err != nil {
					t.Fatal(err)
				}
			}
			upload := func(data []float32) *DeviceBuffer {
				t.Helper()
				b, err := NewDeviceBufferF32(data)
				check(err)
				t.Cleanup(b.Release)
				return b
			}
			qkv, ba := values(tokens*stride, 3), values(2*tokens*heads, 5)
			filters, history := values(tc.taps*channels, 7), values((tc.taps-1)*channels, 11)
			bias, rate := values(heads, 13), values(heads, 17)
			ba[0], ba[1] = -30, 30
			ba[heads], ba[heads+1] = -12, 12
			for i := range rate {
				rate[i] -= .75
			}
			p := GatedDeltaPreparation128{
				QKV: upload(qkv), BetaAlpha: upload(ba), Filters: upload(filters), TimeBias: upload(bias), Rate: upload(rate),
				Query: upload(make([]float32, tokens*keyWidth)), Key: upload(make([]float32, tokens*keyWidth)),
				Value: upload(make([]float32, tokens*valueWidth)), Decay: upload(make([]float32, tokens*heads)),
				Beta: upload(make([]float32, tokens*heads)), Tokens: tokens, KeyHeads: keyHeads,
				ValueHeads: heads, Taps: tc.taps, QKVStride: stride,
			}
			if tc.taps > 1 {
				p.History = upload(history)
			}
			r, err := NewRecorder()
			check(err)
			defer r.Free()
			bad := p
			bad.Query = p.Key
			if err := r.PrepareGatedDelta128(bad); err == nil {
				t.Fatal("accepted aliased query and key")
			}
			check(r.PrepareGatedDelta128(p))
			check(r.Finish())
			wantQ, wantK, wantV := make([]float32, tokens*keyWidth), make([]float32, tokens*keyWidth), make([]float32, tokens*valueWidth)
			wantDecay, wantBeta := make([]float32, tokens*heads), make([]float32, tokens*heads)
			for token := range tokens {
				row := make([]float64, channels)
				for i := range row {
					for tap := range tc.taps {
						at := token + tap + 1 - tc.taps
						if at < 0 {
							row[i] += float64(history[(at+tc.taps-1)*channels+i]) * float64(filters[tap*channels+i])
						} else {
							row[i] += float64(qkv[at*stride+i]) * float64(filters[tap*channels+i])
						}
					}
					row[i] /= 1 + math.Exp(-row[i])
				}
				for h := range 2 * keyHeads {
					head := row[h*width:][:width]
					var sum float64
					for _, value := range head {
						sum += value * value
					}
					divisor := math.Sqrt(sum + 1e-6)
					for i, value := range head {
						if h < keyHeads {
							wantQ[token*keyWidth+h*width+i] = float32(value / (divisor * math.Sqrt(width)))
						} else {
							wantK[token*keyWidth+(h-keyHeads)*width+i] = float32(value / divisor)
						}
					}
				}
				for i, value := range row[2*keyWidth:] {
					wantV[token*valueWidth+i] = float32(value)
				}
				for h := range heads {
					alpha := float64(ba[(2*token+1)*heads+h] + bias[h])
					softplus := max(alpha, 0) + math.Log1p(math.Exp(-math.Abs(alpha)))
					wantDecay[token*heads+h] = float32(math.Exp(float64(rate[h]) * softplus))
					wantBeta[token*heads+h] = float32(1 / (1 + math.Exp(-float64(ba[2*token*heads+h]))))
				}
			}
			for _, output := range []struct {
				name string
				buf  *DeviceBuffer
				want []float32
			}{{"query", p.Query, wantQ}, {"key", p.Key, wantK}, {"value", p.Value, wantV},
				{"decay", p.Decay, wantDecay}, {"beta", p.Beta, wantBeta}} {
				got := make([]float32, len(output.want))
				check(output.buf.DownloadF32(got))
				for i, value := range got {
					if delta := math.Abs(float64(value - output.want[i])); !(delta < 2e-6) {
						t.Fatalf("%s[%d] = %g, want %g", output.name, i, value, output.want[i])
					}
				}
			}
			if p.History != nil {
				unchanged := make([]float32, len(history))
				check(p.History.DownloadF32(unchanged))
				if !slices.Equal(unchanged, history) {
					t.Fatal("preparation modified the prefix")
				}
			}
			// Independent rows advance their own slots. Reset two slots
			// with stale history and leave the intervening slot untouched.
			states := []uint32{4, 9, 0, 0, 3, 0, 1, 7}
			slotSize := (tc.taps - 1) * channels
			want := values(5*slotSize, 19)
			if slotSize > 0 {
				p.History = upload(want)
			}
			batch, err := NewRecorder()
			check(err)
			defer batch.Free()
			check(batch.prepareGatedDelta128(p, states, nil, 0, 0))
			check(batch.Finish())
			gotV := make([]float32, tokens*valueWidth)
			check(p.Value.DownloadF32(gotV))
			for row := range tokens {
				slot := int(states[2*row])
				h := want[slot*slotSize:][:slotSize]
				if states[2*row+1] == 0 {
					clear(h)
				}
				x := qkv[row*stride:][:channels]
				for i := range valueWidth {
					c := 2*keyWidth + i
					sum := float64(x[c]) * float64(filters[slotSize+c])
					for j := c; j < slotSize; j += channels {
						sum += float64(h[j]) * float64(filters[j])
					}
					v := sum / (1 + math.Exp(-sum))
					if delta := math.Abs(float64(gotV[row*valueWidth+i]) - v); !(delta < 2e-6) {
						t.Fatalf("slot %d value %d differs by %g", slot, i, delta)
					}
				}
				if slotSize > 0 {
					copy(h, h[channels:])
					copy(h[slotSize-channels:], x)
				}
			}
			if slotSize > 0 {
				got := make([]float32, len(want))
				check(p.History.DownloadF32(got))
				if !slices.Equal(got, want) {
					t.Fatal("incorrect batched convolution history")
				}
			}
		})
	}
}

func TestGatedDeltaOutput128(t *testing.T)     { testGatedDeltaOutput128(t, false) }
func TestGatedDeltaOutputSiLU128(t *testing.T) { testGatedDeltaOutput128(t, true) }

func testGatedDeltaOutput128(t *testing.T, silu bool) {
	if !Available() {
		t.Skip("no Metal device")
	}
	const width, heads, tokens, offset = 128, 3, 4, 5
	const row, stride = heads * width, heads*width + offset + 2
	const epsilon = 1e-6
	check := func(err error) {
		t.Helper()
		if err != nil {
			t.Fatal(err)
		}
	}
	upload := func(data []float32) *DeviceBuffer {
		t.Helper()
		b, err := NewDeviceBufferF32(data)
		check(err)
		t.Cleanup(b.Release)
		return b
	}
	x, logits, gain := make([]float32, tokens*row+1), make([]float32, tokens*stride), make([]float32, width)
	for i := range x {
		x[i] = float32(math.Sin(float64(i) * .17))
	}
	for i := range logits {
		logits[i] = 4 * float32(math.Cos(float64(i)*.07))
	}
	logits[offset], logits[offset+1] = -30, 30
	for i := range gain {
		gain[i] = 0.75 + float32(i)/256
	}
	const guard = -12345
	x[len(x)-1] = guard
	in, gate, w := upload(x), upload(logits), upload(gain)
	out := upload(x)
	r, err := NewRecorder()
	check(err)
	defer r.Free()
	record := r.GatedDeltaOutput128
	if silu {
		record = r.GatedDeltaOutputSiLU128
	}
	if err := record(in, gate, w, gate, tokens, heads, stride, offset, epsilon); err == nil {
		t.Fatal("accepted gate and output alias")
	}
	check(record(in, gate, w, out, tokens, heads, stride, offset, epsilon))
	check(record(in, gate, w, in, tokens, heads, stride, offset, epsilon))
	check(r.Finish())
	got, inPlace := make([]float32, len(x)), make([]float32, len(x))
	check(out.DownloadF32(got))
	check(in.DownloadF32(inPlace))
	if !slices.Equal(got, inPlace) || got[len(got)-1] != guard {
		t.Fatal("in-place output differs or a write passed the last active row")
	}
	for token := range tokens {
		for h := range heads {
			base := token*row + h*width
			var squares float64
			for _, value := range x[base:][:width] {
				squares += float64(value * value)
			}
			scale := float32(1 / math.Sqrt(squares/width+epsilon))
			for i, value := range x[base:][:width] {
				logit := logits[token*stride+offset+h*width+i]
				want := value * scale * gain[i] / (1 + float32(math.Exp(-float64(logit))))
				if silu {
					want *= logit
				}
				if delta := math.Abs(float64(got[base+i] - want)); !(delta < 2e-6*max(1, math.Abs(float64(want)))) {
					t.Fatalf("token %d head %d value %d: got %g, want %g", token, h, i, got[base+i], want)
				}
			}
		}
	}
}

func BenchmarkGatedDeltaPair128(b *testing.B) {
	if !Available() {
		b.Skip("no Metal device")
	}
	const width, keyHeads, heads = 128, 16, 32
	rng := rand.New(rand.NewPCG(337, 73))
	makeValues := func(n int, scale float32) []float32 {
		x := make([]float32, n)
		for i := range x {
			x[i] = scale * (2*rng.Float32() - 1)
		}
		return x
	}
	initial := makeValues(heads*width*width, 0.03)
	q, k := makeValues(2*keyHeads*width, .05), makeValues(2*keyHeads*width, .05)
	v := makeValues(2*heads*width, .8)
	decay, beta := make([]float32, 2*heads), make([]float32, 2*heads)
	for i := range decay {
		decay[i] = 0.92
		beta[i] = 0.4
	}
	for _, tc := range []struct {
		name    string
		workers int
	}{{"TwoSteps", 0}, {"Fused1", 1}, {"Fused8", 8}} {
		b.Run(tc.name, func(b *testing.B) {
			first, err := NewDeviceBufferF32(initial)
			if err != nil {
				b.Fatal(err)
			}
			defer first.Release()
			second, err := NewDeviceBufferF32(initial)
			if err != nil {
				b.Fatal(err)
			}
			defer second.Release()
			out := make([]float32, len(v))
			kh, vh := keyHeads*width, heads*width
			b.ReportAllocs()
			for b.Loop() {
				if tc.workers == 0 {
					if err := first.StepGatedDelta128(out[:vh], q[:kh], k[:kh], v[:vh], decay[:heads], beta[:heads]); err != nil {
						b.Fatal(err)
					}
					if err := first.StepGatedDelta128Into(second, out[vh:], q[kh:], k[kh:], v[vh:], decay[heads:], beta[heads:]); err != nil {
						b.Fatal(err)
					}
				} else if err := first.StepGatedDeltaPair128(second, out, q, k, v, decay, beta, tc.workers); err != nil {
					b.Fatal(err)
				}
				first, second = second, first
			}
		})
	}
}

func TestGatedDeltaHistory(t *testing.T) {
	if !Available() {
		t.Skip("no Metal device")
	}
	// Cross the 256-span inline argument limit. Include an untouched
	// slot, reversed slots, short overlapping shifts and strided inputs.
	const slots, keep, width, stride = 258, 3, 128, 256
	input := make([]float32, slots*4*stride)
	history := make([]float32, slots*keep*width)
	for i := range input {
		input[i] = float32(i + 1)
	}
	for i := range history {
		history[i] = -float32(i + 1)
	}
	want := slices.Clone(history)
	spans := make([][4]uint32, slots-1)
	for i := range spans {
		start, rows, slot, pos := 4*i, 1+i%4, slots-1-i, i%3
		spans[i] = [4]uint32{uint32(start), uint32(rows), uint32(slot), uint32(pos)}
		window := want[slot*keep*width:][:keep*width]
		if pos == 0 {
			clear(window)
		}
		for j := range rows {
			copy(window, window[width:])
			copy(window[(keep-1)*width:], input[(start+j)*stride:][:width])
		}
	}
	src, err := NewDeviceBufferF32(input)
	if err != nil {
		t.Fatal(err)
	}
	defer src.Release()
	dst, err := NewDeviceBufferF32(history)
	if err != nil {
		t.Fatal(err)
	}
	defer dst.Release()
	r, err := NewConcurrentRecorder()
	if err != nil {
		t.Fatal(err)
	}
	defer r.Free()
	for _, bad := range [][][4]uint32{nil, {{0, 0, 1, 1}}, {{0, 1, slots, 1}}, {{slots * 4, 1, 0, 1}}, {{0, 1, 0, 0}, {1, 1, 0, 1}}} {
		if err := r.gatedDeltaHistory(src, dst, keep, width, stride, bad); err == nil {
			t.Fatalf("accepted spans %v", bad)
		}
	}
	if err := r.gatedDeltaHistory(src, dst, keep, width, stride, spans); err != nil {
		t.Fatal(err)
	}
	if err := r.Finish(); err != nil {
		t.Fatal(err)
	}
	if err := dst.DownloadF32(history); err != nil {
		t.Fatal(err)
	}
	for i, v := range history {
		if v != want[i] {
			t.Fatalf("history[%d]=%g, want %g", i, v, want[i])
		}
	}
}

func TestGatedDeltaSpanGrid(t *testing.T) {
	for _, spans := range [][][4]uint32{
		{}, {{0, 0, 1, 0}}, {{0, 1, 512, 0}}, {{3, 2, 1, 0}},
		{{0, 2, 1, 0}, {2, 1, 1, 1}}, {{0, 2, 1, 0}, {1, 2, 2, 1}},
	} {
		if slots, _, _ := gatedDeltaGrid(nil, spans, 4); slots != 0 {
			t.Errorf("accepted invalid spans %v", spans)
		}
	}
	spans := make([][4]uint32, 257)
	for i := range spans {
		spans[i] = [4]uint32{uint32(i), 1, uint32(511 - i), 0}
	}
	if slots, _, _ := gatedDeltaGrid(nil, spans, 257); slots != 0 {
		t.Fatal("accepted more than 4 KiB of inline spans")
	}
	if slots, height, _ := gatedDeltaGrid(nil, spans[:256], 256); slots != 512 || height != 1 {
		t.Fatalf("full descriptor block: slots=%d height=%d", slots, height)
	}
}

// Leave the leading decode row and an unused slot untouched. The fresh
// prompt must ignore stale convolution history and recurrent state.
func TestGatedDeltaPromptSpans(t *testing.T) {
	if !Available() {
		t.Skip("no Metal device")
	}
	const rows, slots, width, taps = 6, 3, 128, 4
	const channels, stride = 3 * width, 4 * width
	spans := [][4]uint32{{1, 2, 2, 0}, {3, 3, 0, 7}}
	check := func(err error) {
		t.Helper()
		if err != nil {
			t.Fatal(err)
		}
	}
	buffer := func(n, seed int) *DeviceBuffer {
		t.Helper()
		values := make([]float32, n)
		for i := range values {
			values[i] = float32((i*seed)%97-48) / 128
		}
		b, err := NewDeviceBufferF32(values)
		check(err)
		t.Cleanup(b.Release)
		return b
	}
	run := func(grouped bool) []float32 {
		r, err := NewConcurrentRecorder()
		check(err)
		defer r.Free()
		p := GatedDeltaPreparation128{
			QKV: buffer(rows*stride, 3), BetaAlpha: buffer(2*rows, 7),
			Filters: buffer(taps*channels, 11), History: buffer(slots*(taps-1)*channels, 13),
			TimeBias: buffer(1, 5), Rate: buffer(1, 1), Tokens: rows,
			KeyHeads: 1, ValueHeads: 1, Taps: taps, QKVStride: stride,
			Query: buffer(rows*width, 17), Key: buffer(rows*width, 19), Value: buffer(rows*width, 23),
			Decay: buffer(rows, 29), Beta: buffer(rows, 31),
		}
		state, out := buffer(slots*width*width, 37), buffer(rows*width, 41)
		if grouped {
			check(r.prepareGatedDelta128(p, nil, spans, 0, 0))
		} else {
			for _, span := range spans {
				part := p
				part.Tokens = int(span[1])
				slot := int(span[2])
				if span[3] == 0 {
					part.History, err = newZeroDeviceBuffer((taps-1)*channels, 4)
					check(err)
					t.Cleanup(part.History.Release)
					slot = 0
				}
				check(r.prepareGatedDelta128(part, nil, nil, slot, int(span[0])))
			}
		}
		check(r.Barrier())
		rec := decodeRecorder{r}
		if grouped {
			check(rec.GatedDeltaSpans128(p.Query, p.Key, p.Value, p.Decay, p.Beta, state, out, rows, 1, 1, spans))
		} else {
			for _, span := range spans {
				check(rec.GatedDeltaSlot128(p.Query, p.Key, p.Value, p.Decay, p.Beta, state, out,
					int(span[1]), 1, 1, int(span[2]), int(span[0]), span[3] == 0))
			}
		}
		check(r.Finish())
		var all []float32
		for _, b := range []*DeviceBuffer{p.Query, p.Key, p.Value, p.Decay, p.Beta, p.History, state, out} {
			values := make([]float32, b.n)
			check(b.DownloadF32(values))
			all = append(all, values...)
		}
		return all
	}
	want, got := run(false), run(true)
	for i, v := range want {
		if got[i] != v {
			t.Fatalf("value %d = %g, want %g", i, got[i], v)
		}
	}
}
