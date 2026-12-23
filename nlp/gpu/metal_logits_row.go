package gpu

import (
	"fmt"

	"github.com/jxsl13/goai/backend/gpudecode"
)

// metalLogitsRow presents one row of a completed logits buffer as a buffer of
// its own, so that the samplers for whole batches can also draw row by row.
type metalLogitsRow struct {
	buffer
	owner     *batchedMetalDecoder
	row, cols int
	copied    bool // the row is in owner.logitsRow
}

// copy moves the row to a separate buffer for kernels that start at row 0.
func (l *metalLogitsRow) copy() (buffer, error) {
	b := l.owner
	out, err := b.logitsRow.ensure(&b.model.ops, l.cols)
	if err != nil || l.copied {
		return out, err
	}
	if len(b.logitsRowHost) < l.cols {
		b.logitsRowHost = make([]float32, l.cols)
	}
	host := b.logitsRowHost[:l.cols]
	if err := firstErr(l.DownloadF32(host), out.UploadF32(host)); err != nil {
		return nil, err
	}
	l.copied = true
	return out, nil
}

func (l *metalLogitsRow) unsupported(what string) error {
	return fmt.Errorf("nlp/gpu: Metal logits row lacks %s", what)
}

func (l *metalLogitsRow) DownloadF32(dst []float32) error { return l.DownloadF32Range(0, dst) }

func (l *metalLogitsRow) DownloadF32Range(offset int, dst []float32) error {
	device, ok := l.buffer.(interface {
		DownloadF32Range(int, []float32) error
	})
	if !ok || offset < 0 || offset > l.cols || len(dst) > l.cols-offset {
		return l.unsupported("this download")
	}
	return device.DownloadF32Range(l.row*l.cols+offset, dst)
}

func (l *metalLogitsRow) GatherF32Into(positions []uint32, dst []float32) error {
	for i, id := range positions {
		if int(id) >= l.cols || len(dst) != len(positions) {
			return l.unsupported("this gather")
		}
		if err := l.DownloadF32Range(int(id), dst[i:i+1]); err != nil {
			return err
		}
	}
	return nil
}

func (l *metalLogitsRow) TopKRowsInto(width, k int, greedy, indices []int32, values []float32) error {
	device, ok := l.buffer.(interface {
		TopKRowsAt(int, int, int, []int32, []int32, []float32) error
	})
	if !ok || width != l.cols || len(indices) != k {
		return l.unsupported("top-k")
	}
	return device.TopKRowsAt(l.row, width, k, greedy, indices, values)
}

func (l *metalLogitsRow) AdjustedTopKRowInto(row, n int, counts []int32, biasIDs []uint32, bias []float32, repetition, frequency, presence float64, indices []int32, values []float64) (bool, error) {
	device, ok := l.buffer.(adjustedTopKIntoer)
	if !ok || row != 0 || n != l.cols {
		return false, l.unsupported("adjusted top-k")
	}
	return device.AdjustedTopKRowInto(l.row, n, counts, biasIDs, bias, repetition, frequency, presence, indices, values)
}

func (l *metalLogitsRow) MaskedArgmaxRowsInto(width int, masks []uint32, indices []int32) error {
	out, err := l.copy()
	if err != nil {
		return err
	}
	return (&metalBatchLogits{buf: out, rows: 1, cols: width}).maskedArgmax(masks, indices)
}

func (l *metalLogitsRow) SampleMaskedRowsInto(width int, masks []uint32, draws []gpudecode.MaskedSampleDraw, results []gpudecode.MaskedSampleResult) error {
	out, err := l.copy()
	if err != nil {
		return err
	}
	return (&metalBatchLogits{buf: out, rows: 1, cols: width}).sampleMaskedRows(masks, draws, results)
}
