package realfft

import (
	"testing"

	"github.com/jxsl13/goai/tensor"
)

var frameCases = []imageCase{
	{"tile", 3, 256, 128, tensor.F32},
	{"panorama", 1, 96, 384, tensor.F32},
	{"mixed32", 2, 144, 480, tensor.F32},
	{"five", 1, 200, 400, tensor.F32},
	{"portrait", 1, 640, 480, tensor.F32},
	{"fullhd", 1, 1080, 1920, tensor.F32},
}

func BenchmarkFrameFFT(b *testing.B)  { benchmarkImages(b, frameCases) }
func TestExportFrameFFT(t *testing.T) { exportImageFFT(t, frameCases) }
