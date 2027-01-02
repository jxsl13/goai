package classic

import (
	"fmt"
	"math"
	"slices"
)

// EvaluateInto computes [KNNClassifier.PredictProba] and
// [KNNClassifier.Predict] with one neighbor search per query.
// Pass nil for either unwanted result. Probabilities are row-major
// in [KNNClassifier.Classes] order, with one label per query.
// The destinations must be disjoint from the inputs and model.
// Validation errors leave both destinations unchanged.
func (m *KNNClassifier) EvaluateInto(probabilities []float64, labels []int, x [][]float64) error {
	if !m.fitted {
		return fmt.Errorf("classic: KNNClassifier.EvaluateInto before Fit")
	}
	if err := m.checkNeighbors(x, m.nFeat); err != nil {
		return err
	}
	if err := m.checkBatch(len(x), probabilities, labels); err != nil {
		return err
	}
	if probabilities != nil || labels != nil {
		m.evaluateDense(x, probabilities, labels, true)
	}
	return nil
}

// EvaluateCSRInto computes [KNNClassifier.PredictProbaCSR] and
// [KNNClassifier.PredictCSR] together. The destination layout and
// validation rules match [KNNClassifier.EvaluateInto].
func (m *KNNClassifier) EvaluateCSRInto(probabilities []float64, labels []int, x CSR) error {
	if err := m.checkCSR(x, m.nFeat); err != nil {
		return err
	}
	if err := m.checkBatch(len(x.RowPtr)-1, probabilities, labels); err != nil {
		return err
	}
	if probabilities != nil || labels != nil {
		m.evaluateSparse(x, probabilities, labels, true)
	}
	return nil
}

func (m *KNNClassifier) checkBatch(n int, p []float64, labels []int) error {
	if labels != nil && len(labels) != n {
		return fmt.Errorf("classic: knn needs %d labels", n)
	}
	if w := len(m.classes); p != nil && (len(p)%w != 0 || len(p)/w != n) {
		return fmt.Errorf("classic: knn needs %d rows of %d probabilities", n, w)
	}
	return nil
}

func (m *KNNClassifier) evaluateDense(x [][]float64, p []float64, labels []int, reuse bool) {
	b := compactQueries(x)
	if b != nil {
		x = b.rows
	}
	m.predictRows(x, m.batchVote(p, labels, reuse))
	if b != nil {
		m.expandBatch(b, p, labels)
	}
}

func (m *KNNClassifier) evaluateSparse(x CSR, p []float64, labels []int, reuse bool) {
	b := compactKNNRows(x)
	if b == nil {
		m.csrRows(x, m.batchVote(p, labels, reuse))
		return
	}
	m.csrSelected(x, b.ids, m.batchVote(p, labels, reuse))
	m.expandBatch(b, p, labels)
}

func (m *KNNClassifier) expandBatch(b *queryBatch, p []float64, labels []int) {
	w := len(m.classes)
	for i := len(b.index) - 1; i >= 0; i-- {
		j := b.index[i]
		if i == j {
			continue
		}
		if labels != nil {
			labels[i] = labels[j]
		}
		if p != nil {
			copy(p[i*w:][:w], p[j*w:][:w])
		}
	}
	b.release()
}

func (m *KNNClassifier) batchVote(p []float64, labels []int, reuse bool) func(int, []neighbour, *knnScratch) {
	w := len(m.classes)
	return func(i int, nb []neighbour, s *knnScratch) {
		if p == nil {
			labels[i] = m.vote(nb, s)
			return
		}
		row := p[i*w:][:w:w]
		if reuse {
			clear(row)
		}
		winner := m.probability(row, nb, s, labels != nil)
		if labels != nil {
			labels[i] = winner
		}
	}
}

func (m *KNNClassifier) voteWinner(scores []float64) int {
	best, bestScore := 0, math.Inf(-1)
	for c, v := range scores {
		if v > bestScore {
			best, bestScore = c, v
		}
	}
	return m.classes[best]
}

// For small neighborhoods in a wide class space, visit only occupied
// columns. Sorting restores the original summation order. Untouched
// columns are already positive zero, even when the total is infinite.
func (m *KNNClassifier) probability(p []float64, nb []neighbour, s *knnScratch, label bool) int {
	m.accumulate(p, nb, s)
	// Decide before division: two distinct sums can round to the same share.
	best := 0
	if len(p) >= 128 && len(nb) <= 16 {
		var ids [16]int
		for i, v := range nb {
			ids[i] = m.yi[v.idx]
		}
		cols := ids[:len(nb)]
		slices.Sort(cols)
		cols = slices.Compact(cols)
		var total float64
		for _, j := range cols {
			total += p[j]
			if label && p[j] > p[best] {
				best = j
			}
		}
		if math.IsNaN(total) && label {
			winner := m.voteWinner(p)
			clear(p)
			return winner
		}
		if total > 0 {
			for _, j := range cols {
				p[j] /= total
			}
		} else {
			clear(p)
		}
		return m.classes[best]
	}
	winner := 0
	if label {
		winner = m.voteWinner(p)
	}
	var total float64
	for _, v := range p {
		total += v
	}
	if total > 0 {
		for j := range p {
			p[j] /= total
		}
	} else {
		clear(p)
	}
	return winner
}

func knnProbabilityRows(n, w int) ([][]float64, []float64, error) {
	if n > math.MaxInt/8/w {
		return nil, nil, fmt.Errorf("classic: knn probability matrix too large")
	}
	rows := make([][]float64, n)
	data := make([]float64, n*w)
	for i := range rows {
		rows[i] = data[i*w:][:w:w]
	}
	return rows, data, nil
}
