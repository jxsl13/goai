//go:build !arm64 || purego || race

package classic

const svcMergeMin = 1536
const svcMergeWidth = 0

type svcMerge struct{}

func (*svcMerge) serial(_ int) bool   { return false }
func (*svcMerge) useDense(_ int) bool { return false }

func newSVCMerge(_ *CSR) svcMerge                            { return svcMerge{} }
func (*svcMerge) distances(_ []float64, _ csrRow, _ int) int { return 0 }
