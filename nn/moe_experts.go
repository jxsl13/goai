package nn

import (
	"runtime"

	"github.com/jxsl13/goai/autograd"
	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/internal/parallel"
	"github.com/jxsl13/goai/tensor"
)

// Each SwiGLU records five ordinary operations. Give concurrent experts
// private recorders, then replay their records in the original order.
// The caller's tape is never accessed concurrently.
type expertRecord struct {
	op      backend.Op
	in, out []*tensor.Tensor
	attrs   backend.Attrs
}
type expertRecorder struct {
	ops []expertRecord
	err error
}

func (r *expertRecorder) Record(op backend.Op, in, out []*tensor.Tensor, attrs backend.Attrs) {
	r.ops = append(r.ops, expertRecord{op, in, out, attrs})
}

func (m *SparseMoE) trainExperts(ctx *backend.Context, parts []*tensor.Tensor, experts []int) error {
	tape, ok := ctx.Recorder.(*autograd.Tape)
	if !ok || tape.AnomalyDetectionEnabled() || runtime.GOMAXPROCS(0) == 1 || len(experts) < 4 {
		for i, e := range experts {
			out, err := m.Experts[e].Forward(ctx, parts[i])
			if err != nil {
				return err
			}
			parts[i] = out
		}
		return nil
	}
	records := make([]expertRecorder, len(experts))
	ops := make([]expertRecord, 5*len(experts))
	parallel.Rows(len(experts), func(lo, hi int) {
		for i := lo; i < hi; i++ {
			r := &records[i]
			r.ops = ops[5*i : 5*i : 5*i+5]
			parts[i], r.err = m.Experts[experts[i]].Forward(ctx.WithRecorder(r), parts[i])
		}
	})
	for _, r := range records {
		for _, op := range r.ops {
			tape.Record(op.op, op.in, op.out, op.attrs)
		}
		if r.err != nil {
			return r.err
		}
	}
	return nil
}
