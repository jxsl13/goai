package gpu

import "slices"

type nemotronCheckpoint struct {
	prefix []int
	state  buffer
}

// Keep a full tile between the last periodic state and the suffix state.
func nemotronPeriodicCount(tokens int) int {
	return min(nemotronPeriodicLimit, max(0, tokens-2*nemotronBranchRows)/nemotronChunkRows)
}

func (d *singleDecoder) trimPeriodic(pos int) {
	for len(d.periodic) > 0 {
		i := len(d.periodic) - 1
		if len(d.periodic[i].prefix) <= pos {
			return
		}
		d.periodic[i].state.Release()
		d.periodic[i] = nemotronCheckpoint{}
		d.periodic = d.periodic[:i]
	}
}

// A scan can capture one intermediate state. Prefer the suffix checkpoint
// if a resumed chunk also crosses an interval boundary.
func (s *singleSequence) checkpointCut(start, end int) int {
	if n := len(s.branch); n > start && n <= end {
		return n
	}
	if s.periodicLimit <= 0 {
		return 0
	}
	last := (len(s.branch) - nemotronBranchRows) / s.interval
	index := min(end/s.interval, last)
	if index <= last-s.periodicLimit || index*s.interval <= start {
		return 0
	}
	return index * s.interval
}

// Keep the newest periodic checkpoints within both limits. Reserve
// space for the suffix and final-token states before entering prefill.
func (s *singleSequence) prepareNemotronCheckpoint(start, end int) (int, buffer) {
	cut := s.checkpointCut(start, end)
	if cut == 0 {
		return 0, nil
	}
	d := s.owner
	if cut == len(s.branch) {
		d.clearBranch()
	} else if len(d.periodic) >= s.periodicLimit {
		d.periodic[0].state.Release()
		d.periodic = slices.Delete(d.periodic, 0, 1)
	}
	// An optional allocation failure only costs a future cache hit.
	snapshot, _ := d.dec.ops.scratchBuffer(int(d.dec.nemotronH.snapshotBytes / 4))
	return cut, snapshot
}

func (s *singleSequence) commitNemotronCheckpoint(cut int, data buffer) {
	d := s.owner
	prefix := slices.Clone(s.branch[:cut])
	if cut == len(s.branch) {
		d.branch, d.branchState = prefix, data
		return
	}
	d.periodic = append(d.periodic, nemotronCheckpoint{prefix, data})
}
