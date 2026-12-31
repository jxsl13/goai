package cpu

import (
	"fmt"
	"math"
	"runtime"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/internal/distill"
	"github.com/jxsl13/goai/internal/simd"
	"github.com/jxsl13/goai/tensor"
)

// The fast F64 path for knowledge distillation has (a) both softmax exp passes
// vectorised via simd.ExpSumF64 and (b) the two per-element math.Log eliminated: since
// log p[j] = zt[j]/T − mt − log Σt and log q[j] = zs[j]/T − ms − log Σs, the KL term
// collapses to p[j]·((zt[j]−zs[j])/T + C) with a per-ROW constant C = (ms−mt)+(logΣs−logΣt)
// — 2 logs/row instead of 2c. Tolerance-gated (ADR-0021 f64 vexp), gated by vexpF64Fast;
// The default path keeps the exact reference KL formula and ordered sum.
func distillKernelCPU(ctx *backend.Context, in []*tensor.Tensor, attrs backend.Attrs) ([]*tensor.Tensor, error) {
	if len(in) == 2 && vexpF64Fast &&
		in[0].Dtype() == tensor.F64 && in[1].Dtype() == tensor.F64 &&
		in[0].Ndim() == 2 && in[1].Ndim() == 2 {
		zs, zt := in[0], in[1]
		b, c := zs.Shape()[0], zs.Shape()[1]
		pa, _ := attrs.(backend.DistillAttrs)
		pa = pa.WithDefaults()
		temp := pa.Temperature
		if b > 0 && zt.Shape()[0] == b && zt.Shape()[1] == c && temp > 0 {
			ss := zs.Contiguous().Storage().F64()
			ts := zt.Contiguous().Storage().F64()
			invT := 1 / temp
			p := make([]float64, c)
			qs := make([]float64, c)
			tsc := make([]float64, c)
			ssc := make([]float64, c)
			var total float64
			for i := 0; i < b; i++ {
				zti := ts[i*c : i*c+c]
				zsi := ss[i*c : i*c+c]
				mt := math.Inf(-1)
				for j, z := range zti {
					v := z * invT
					tsc[j] = v
					if v > mt {
						mt = v
					}
				}
				sumT := simd.ExpSumF64(p, tsc, mt) // p[j] = exp(zt[j]/T − mt)
				ms := math.Inf(-1)
				for j, z := range zsi {
					v := z * invT
					ssc[j] = v
					if v > ms {
						ms = v
					}
				}
				sumS := simd.ExpSumF64(qs, ssc, ms) // Σs only (qs is scratch)
				invSumT := 1 / sumT
				cc := (ms - mt) + (math.Log(sumS) - math.Log(sumT))
				var kl float64
				for j := 0; j < c; j++ {
					if pj := p[j] * invSumT; pj > 0 {
						kl += pj * ((zti[j]-zsi[j])*invT + cc)
					}
				}
				total += temp * temp * kl
			}
			out := tensor.NewOn(ctx.Device(), zs.Dtype(), tensor.Shape{})
			out.SetF64(total / float64(b))
			return []*tensor.Tensor{out}, nil
		}
	}
	// The default ARM64 build has ordered vector exp and log for both
	// dtypes. Keep the existing native FP64 SIMD path above.
	if len(in) == 2 && in[0].Dtype() == in[1].Dtype() &&
		(in[0].Dtype() == tensor.F32 || runtime.GOARCH == "arm64" && in[0].Dtype() == tensor.F64) &&
		in[0].Ndim() == 2 && in[1].Ndim() == 2 {
		zs, zt := in[0], in[1]
		pa, _ := attrs.(backend.DistillAttrs)
		temp := pa.WithDefaults().Temperature
		if zs.Shape()[0] > 0 && zt.Shape().Equal(zs.Shape()) && temp > 0 {
			loss := distillExact(zs, zt, nil, temp)
			out := tensor.NewOn(ctx.Device(), zs.Dtype(), tensor.Shape{})
			out.SetF64(loss)
			return []*tensor.Tensor{out}, nil
		}
	}
	// WithBackend preserves explicit routes. Reusing an OpDistill CPU
	// override here would dispatch the same fallback recursively.
	ref := backend.Reference()
	if ref == nil {
		return nil, fmt.Errorf("cpu: distillation fallback requires the reference backend")
	}
	return backend.Execute(&backend.Context{Backend: ref}, backend.OpDistill, in, attrs)
}

// DistillLossAndGrad computes a terminal distillation loss and its unit-seeded
// student gradient. Return nils to request the ordinary tape for other modes.
func (b *Backend) DistillLossAndGrad(student, teacher *tensor.Tensor, temp float64) (*tensor.Tensor, *tensor.Tensor) {
	if b != std || student == nil || teacher == nil || student.Ndim() != 2 || !student.Shape().Equal(teacher.Shape()) ||
		student.Device().Kind() != tensor.KindCPU || teacher.Device().Kind() != tensor.KindCPU ||
		student.Dtype() != teacher.Dtype() || !(temp > 0) {
		return nil, nil
	}
	dt := student.Dtype()
	if dt != tensor.F32 && (dt != tensor.F64 || vexpF64Fast || runtime.GOARCH != "arm64") {
		return nil, nil
	}
	rows, width := student.Shape()[0], student.Shape()[1]
	if rows == 0 || width == 0 {
		return nil, nil
	}
	grad := tensor.New(dt, student.Shape())
	v := distillExact(student, teacher, grad, temp)
	return tensor.Full(dt, tensor.Shape{}, v), grad
}

func distillExact(student, teacher, grad *tensor.Tensor, temp float64) float64 {
	rows, width := student.Shape()[0], student.Shape()[1]
	s, so, ss := distill.Rows(student)
	t, to, ts := distill.Rows(teacher)
	if student.Dtype() == tensor.F32 {
		var dst []float32
		if grad != nil {
			dst = grad.Storage().F32()
		}
		return distillRows(s.F32()[so:], t.F32()[to:], dst, ss, ts, rows, width, temp)
	}
	var dst []float64
	if grad != nil {
		dst = grad.Storage().F64()
	}
	return distillRows(s.F64()[so:], t.F64()[to:], dst, ss, ts, rows, width, temp)
}

// Preserve the reference order within each vocabulary and across training rows.
func distillRows[T float32 | float64](student, teacher, grad []T, ss, ts, rows, width int, temp float64) float64 {
	scale := temp / float64(rows)
	contrib := make([]float64, rows)
	parallelWork(rows, 16*width, func(lo, hi int) {
		buf := getF64Raw(2 * width)
		defer putF64(buf)
		p, q := (*buf)[:width], (*buf)[width:]
		for i := lo; i < hi; i++ {
			simd.TemperatureSoftmaxExact(p, teacher[i*ts:][:width], temp)
			simd.TemperatureSoftmaxExact(q, student[i*ss:][:width], temp)
			// distillKL overwrites q. Write the derivative first, with
			// exactly the same FP64 arithmetic as the tape's VJP.
			if grad != nil {
				dst := grad[i*width:][:width]
				distill.StudentGradient(dst, q, p, scale)
			}
			contrib[i] = temp * temp * distillKL(p, q)
		}
	})
	var total float64
	for _, v := range contrib {
		total += v
	}
	return total / float64(rows)
}

// The student probability is dead after log. Keep the teacher probability
// for weighting and skip zero teacher mass, even when both logs are -Inf.
func distillKL(p, q []float64) float64 {
	var kl float64
	if runtime.GOARCH == "arm64" && len(p) >= 32 {
		var scratch [512]float64
		for off := 0; off < len(p); off += len(scratch) {
			end := min(off+len(scratch), len(p))
			a, b := p[off:end], q[off:end]
			simd.LogExact(scratch[:], a)
			simd.LogExact(b, b)
			for j, v := range a {
				if v > 0 {
					kl += v * (scratch[j] - b[j])
				}
			}
		}
		return kl
	}
	for j, v := range p {
		if v > 0 {
			kl += v * (math.Log(v) - math.Log(q[j]))
		}
	}
	return kl
}

func init() {
	std.add(backend.OpDistill, tensor.F64, distillKernelCPU)
	std.add(backend.OpDistill, tensor.F32, distillKernelCPU)
}
