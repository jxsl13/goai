//go:build !arm64 || purego || race

package linalg

func rotateEight(_ []float64, _ int, _ []rotation) bool { return false }

func rankTwoPrefix(_, _, _ []float64, _, _ float64) int { return 0 }

const useEigenPanels = false

func basisPanels(_, _, _ []float64, _ []int, _, _ int) bool { return false }
func (*rotationLog) reversePanel(_ []float64, _ []int)      { panic("unreachable") }

func symmetric8(_, _, _, _ *float64, _, _ int) { panic("unreachable") }
func rankTwo4(_, _, _ *float64, _, _, _ int)   { panic("unreachable") }
func basis4(_, _ *float64, _ int, _ *float64)  { panic("unreachable") }
