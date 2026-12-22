package main

import (
	"encoding/binary"
	"fmt"
	"io"
	"math"
	"slices"
)

type rowCheck struct {
	f      io.ReaderAt
	first  int // absolute position represented by the first row in f
	vocab  int
	buf    []byte
	policy policy
	t      *trace
}

func verify[T ~float32 | ~float64](c *rowCheck, pos int, got []T) error {
	if len(got) != c.vocab {
		return fmt.Errorf("position %d: got vocabulary %d, want %d", pos, len(got), c.vocab)
	}
	c.buf = slices.Grow(c.buf[:0], len(got)*4)[:len(got)*4]
	if _, err := c.f.ReadAt(c.buf, int64(pos-c.first)*int64(len(c.buf))); err != nil {
		return fmt.Errorf("reference position %d: %w", pos, err)
	}
	result := row{Position: pos}
	gotMax, refMax, refSecond := math.Inf(-1), math.Inf(-1), math.Inf(-1)
	var gotNormSq, refNormSq, dot, errorNormSq float64
	reference := func(i int) float64 { return float64(math.Float32frombits(binary.LittleEndian.Uint32(c.buf[i*4:]))) }
	for i, v := range got {
		x, y := float64(v), reference(i)
		if math.IsNaN(x) || math.IsNaN(y) || math.IsInf(x, 0) || math.IsInf(y, 0) {
			return fmt.Errorf("nonfinite logit at position %d ID %d", pos, i)
		}
		if x > gotMax {
			gotMax, result.GoTop = x, i
		}
		if y > refMax {
			refSecond, refMax, result.RefTop = refMax, y, i
		} else if y > refSecond {
			refSecond = y
		}
		gotNormSq += x * x
		refNormSq += y * y
		dot += x * y
		d := x - y
		errorNormSq += d * d
		result.MaxAbs = max(result.MaxAbs, math.Abs(d))
	}
	if len(got) > 1 {
		result.RefMargin = refMax - refSecond
	}
	switch {
	case gotNormSq == 0 && refNormSq == 0:
		result.Cosine = 1
	case gotNormSq > 0 && refNormSq > 0:
		result.Cosine = dot / math.Sqrt(gotNormSq*refNormSq)
	}
	if refNormSq > 0 {
		result.RelativeL2 = math.Sqrt(errorNormSq / refNormSq)
	} else {
		result.RelativeL2 = math.Sqrt(errorNormSq)
	}
	var gotMass, refMass float64
	for i, v := range got {
		gotMass += math.Exp(float64(v) - gotMax)
		refMass += math.Exp(reference(i) - refMax)
	}
	for i, v := range got {
		result.TV += math.Abs(math.Exp(float64(v)-gotMax)/gotMass-math.Exp(reference(i)-refMax)/refMass) * 0.5
	}
	if math.IsNaN(result.Cosine) || math.IsInf(result.RelativeL2, 0) || math.IsNaN(result.RelativeL2) || math.IsNaN(result.TV) {
		return fmt.Errorf("nonfinite error metric at position %d", pos)
	}
	c.t.Rows = append(c.t.Rows, result)
	if result.RefTop != result.GoTop && c.t.FirstTopMismatch == nil {
		c.t.FirstTopMismatch = new(pos)
	}
	if (result.Cosine < c.policy.MinCosine || result.TV > c.policy.MaxTV) && c.t.FirstOutOfTolerance == nil {
		c.t.FirstOutOfTolerance = new(pos)
	}
	return nil
}
