package nn_test

import (
	"fmt"
	"testing"

	"github.com/jxsl13/goai/nn"
	"github.com/jxsl13/goai/tensor"
)

// BenchmarkMixedOptimizerStep measures a warmed optimizer with persistent
// FP64 state. The smaller AdamW case represents a rank-16 adapter.
func BenchmarkMixedOptimizerStep(b *testing.B) {
	benchMixedOptimizerStep(b, []string{"adamw", "sgd", "momentum", "lion"})
}

// Use fixed gradients for both calls to isolate optimizer work from
// the two model evaluations. Measure SAM alone and with AdamW.
func BenchmarkSAMPrecision(b *testing.B) {
	benchMixedOptimizerStep(b, []string{"sam", "samadamw"})
}

type samFixedGrad struct{ s *nn.SAM }

func (o samFixedGrad) Step(grad nn.GradFn) error {
	return o.s.Step(func() (nn.GradFn, error) { return grad, nil })
}

func BenchmarkBF16SGD(b *testing.B) {
	benchOptimizerShapes(b, []string{"sgd", "momentum"}, "bf16-sgd")
}

func BenchmarkAdamWPrecision(b *testing.B) {
	benchOptimizerShapes(b, []string{"adamw"}, "adamw")
}

func BenchmarkAdEMAMixPrecision(b *testing.B) {
	benchMixedOptimizerStep(b, []string{"ademamix"})
}

// Include the SGD update in both filters and fill the four-entry
// window before timing evictions.
func BenchmarkGrokfastPrecision(b *testing.B) {
	benchMixedOptimizerStep(b, []string{"ema", "ma"})
}

func BenchmarkDAdaptPrecision(b *testing.B) {
	benchMixedOptimizerStep(b, []string{"dadapt"})
}

func BenchmarkCautiousPrecision(b *testing.B) {
	benchMixedOptimizerStep(b, []string{"cautious"})
}

func BenchmarkMARSPrecision(b *testing.B) {
	benchMixedOptimizerStep(b, []string{"mars", "marsclip"})
}

func BenchmarkSophiaPrecision(b *testing.B) {
	benchMixedOptimizerStep(b, []string{"sophia", "hessian"})
}

func BenchmarkLAMBPrecision(b *testing.B) {
	benchMixedOptimizerStep(b, []string{"lamb"})
}

func BenchmarkProdigyPrecision(b *testing.B) {
	benchMixedOptimizerStep(b, []string{"prodigy"})
}

func BenchmarkScheduleFreePrecision(b *testing.B) {
	benchMixedOptimizerStep(b, []string{"sfadamw", "sfsgd", "switch"})
}

func BenchmarkAdamMiniPrecision(b *testing.B) {
	benchMixedOptimizerStep(b, []string{"adammini"})
}

func BenchmarkAdafactorPrecision(b *testing.B) {
	benchMixedOptimizerStep(b, []string{"adafactor"})
}

func benchMixedOptimizerStep(b *testing.B, names []string) {
	benchOptimizerShapes(b, names, "")
}

func benchOptimizerShapes(b *testing.B, names []string, suite string) {
	for _, name := range names {
		type shapeCase struct {
			p, g       tensor.Dtype
			rows, cols int
			transpose  bool
		}
		cases := []shapeCase{
			{tensor.F32, tensor.BF16, 4096, 16, false},
			{tensor.F32, tensor.F16, 1024, 1024, false},
			{tensor.F32, tensor.BF16, 1024, 1024, false},
			{tensor.F16, tensor.F16, 1024, 1024, false},
			{tensor.BF16, tensor.BF16, 1024, 1024, false},
			{tensor.BF16, tensor.F32, 1024, 1024, false},
			{tensor.F64, tensor.BF16, 1024, 1024, false},
			{tensor.F32, tensor.F32, 1024, 1024, false},
			{tensor.F32, tensor.F32, 512, 512, true},
			{tensor.F32, tensor.BF16, 512, 512, true},
		}
		if suite == "adamw" {
			cases = append(cases, shapeCase{tensor.F16, tensor.F32, 1024, 1024, false}, shapeCase{tensor.F64, tensor.F64, 1024, 1024, false}, shapeCase{tensor.BF16, tensor.BF16, 4096, 1024, false}, shapeCase{tensor.F32, tensor.BF16, 4096, 1024, false})
		}
		if suite == "bf16-sgd" {
			cases = nil
			for _, shape := range [][2]int{{4096, 16}, {513, 515}, {1024, 1024}, {4096, 1024}} {
				for _, gd := range []tensor.Dtype{tensor.BF16, tensor.F32} {
					cases = append(cases, shapeCase{tensor.BF16, gd, shape[0], shape[1], false})
				}
			}
		}
		for _, tc := range cases {
			// Eval and Train read only optimizer state. Keep one fixture per output type.
			if name == "switch" && (tc.transpose || tc.p != tc.g && tc.p != tensor.F64) {
				continue
			}
			suffix := ""
			if tc.transpose {
				suffix = "-transpose"
			}
			b.Run(fmt.Sprintf("%s-%s-%s-%dx%d%s", name, tc.p, tc.g, tc.rows, tc.cols, suffix), func(b *testing.B) {
				shape := tensor.Shape{tc.rows, tc.cols}
				p, g := tensor.New(tc.p, shape), tensor.New(tc.g, shape)
				for i := range p.Numel() {
					p.SetF64(float64(i%251-125)/256, i/tc.cols, i%tc.cols)
					g.SetF64(float64(i%239-119)/1024, i/tc.cols, i%tc.cols)
				}
				if tc.transpose {
					var err error
					g, err = g.Transpose(0, 1)
					if err != nil {
						b.Fatal(err)
					}
				}
				params := []*tensor.Tensor{p}
				var opt nn.Optimizer
				const lr = 1.0 / 1024
				switch name {
				case "sam", "samadamw":
					var base nn.Optimizer = samNoopBase{}
					if name == "samadamw" {
						base = nn.NewAdamW(params, lr, .01)
					}
					opt = samFixedGrad{nn.NewSAM(params, base)}
				case "ademamix":
					opt = nn.NewAdEMAMix(params, lr, nn.WithAdEMAMixWeightDecay(.01))
				case "ema":
					opt = nn.NewGrokfast(nn.NewSGD(params, lr, 0), params)
				case "ma":
					opt = nn.NewGrokfastMA(nn.NewSGD(params, lr, 0), params, nn.WithGrokfastMAWindow(4))
				case "dadapt":
					opt = nn.NewDAdaptAdam(params, nn.WithDAdaptD0(lr), nn.WithDAdaptWeightDecay(.01))
				case "cautious":
					opt = nn.NewCautiousAdamW(params, lr, nn.WithCautiousWeightDecay(.01))
				case "mars", "marsclip":
					radius := 0.0
					if name == "marsclip" {
						radius = 1
					}
					opt = nn.NewMARS(params, lr, nn.WithMARSWeightDecay(.01), nn.WithMARSClip(radius))
				case "sophia", "hessian":
					layer := nn.NewSophia(params, lr, nn.WithSophiaWeightDecay(.01))
					estimate := tensor.New(tc.g, shape)
					for i := range estimate.Numel() {
						estimate.SetF64(float64(i%127)/4, i/tc.cols, i%tc.cols)
					}
					if tc.transpose {
						var err error
						estimate, err = estimate.Transpose(0, 1)
						if err != nil {
							b.Fatal(err)
						}
					}
					hess := func(*tensor.Tensor) *tensor.Tensor { return estimate }
					if err := layer.UpdateHessian(hess); err != nil {
						b.Fatal(err)
					}
					if name == "hessian" {
						b.ReportAllocs()
						for b.Loop() {
							if err := layer.UpdateHessian(hess); err != nil {
								b.Fatal(err)
							}
						}
						return
					}
					opt = layer
				case "lamb":
					opt = nn.NewLAMB(params, lr, nn.WithLAMBWeightDecay(.01))
				case "prodigy":
					// Use a large enough initial distance to move half weights on the first step.
					opt = nn.NewProdigy(params, nn.WithProdigyD0(lr), nn.WithProdigyWeightDecay(.01))
				case "sfadamw", "switch":
					opt = nn.NewScheduleFreeAdamW(params, lr, nn.WithScheduleFreeWeightDecay(.01))
				case "sfsgd":
					opt = nn.NewScheduleFreeSGD(params, lr, nn.WithScheduleFreeWeightDecay(.01))
				case "adammini":
					opt = nn.NewAdamMini(params, lr, nn.WithAdamMiniWeightDecay(0.01))
				case "adafactor":
					opt = nn.NewAdafactor(params)
				case "adamw":
					opt = nn.NewAdamW(params, lr, 0.01)
				case "sgd":
					opt = nn.NewSGD(params, lr, 0)
				case "momentum":
					opt = nn.NewSGD(params, lr, 0.9)
				case "lion":
					opt = nn.NewLion(params, lr, nn.WithLionWeightDecay(0.01))
				}
				grad := func(*tensor.Tensor) *tensor.Tensor { return g }
				if name == "mars" || name == "marsclip" || name == "cautious" || name == "ema" || name == "ma" {
					// Alternate two gradients to exercise correction and masking after warmup.
					other := tensor.New(tc.g, shape)
					for i := range other.Numel() {
						other.SetF64(float64(i%211-105)/1024, i/tc.cols, i%tc.cols)
					}
					if tc.transpose {
						other, _ = other.Transpose(0, 1)
					}
					grad = func(*tensor.Tensor) *tensor.Tensor { g, other = other, g; return other }
				}
				if name == "ma" || name == "ema" {
					for range 3 {
						if err := opt.Step(grad); err != nil {
							b.Fatal(err)
						}
					}
				}
				if err := opt.Step(grad); err != nil {
					b.Fatal(err)
				}
				b.ReportAllocs()
				if name == "switch" {
					sf := opt.(*nn.ScheduleFree)
					for b.Loop() {
						sf.Eval()
						sf.Train()
					}
					return
				}
				for b.Loop() {
					if err := opt.Step(grad); err != nil {
						b.Fatal(err)
					}
				}
			})
		}
	}
}
