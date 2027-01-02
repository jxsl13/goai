package nn_test

import (
	"fmt"
	"testing"

	"github.com/jxsl13/goai/autograd"
	"github.com/jxsl13/goai/backend"
	_ "github.com/jxsl13/goai/backend/cpu"
	_ "github.com/jxsl13/goai/backend/ref"
	"github.com/jxsl13/goai/nn"
	"github.com/jxsl13/goai/tensor"
)

func BenchmarkHalfProjection(b *testing.B) {
	benchProjections(b, []tensor.Dtype{tensor.F16, tensor.BF16}, []string{"MatMul", "Forward", "Training"})
}
func BenchmarkSwiGLUWorkspace(b *testing.B) {
	benchProjections(b, []tensor.Dtype{tensor.F16, tensor.BF16, tensor.F32, tensor.F64}, []string{"Training", "Workspace"})
}
func benchProjections(b *testing.B, types []tensor.Dtype, kinds []string) {
	benchProjectionSizes(b, types, kinds, [][3]int{{32, 128, 384}, {128, 256, 768}, {128, 512, 1536}})
}

func BenchmarkSwiGLUPairs(b *testing.B) {
	benchProjectionSizes(b, []tensor.Dtype{tensor.F32, tensor.F64}, []string{"Workspace"}, [][3]int{
		{128, 256, 768}, {128, 512, 1536}, {256, 256, 768}, {256, 512, 1536}, {512, 256, 768}, {512, 512, 1536}, {1024, 256, 768},
	})
}

func benchProjectionSizes(b *testing.B, types []tensor.Dtype, kinds []string, sizes [][3]int) {
	for _, dt := range types {
		for _, size := range sizes {
			m, k, n := size[0], size[1], size[2]
			fixture := func(rows, cols, offset int) *tensor.Tensor {
				x := tensor.New(tensor.F32, tensor.Shape{rows, cols})
				for i := range x.Storage().F32() {
					x.Storage().F32()[i] = float32((i*73+offset)%251-125) / 2048
				}
				return x.Cast(dt)
			}
			x, g := fixture(m, k, 0), fixture(m, k, 41)
			layer := &nn.SwiGLU{Wgate: fixture(k, n, 11), Wup: fixture(k, n, 37), Wdown: fixture(n, k, 79)}
			for _, kind := range kinds {
				b.Run(fmt.Sprintf("%s-%s-%dx%dx%d", kind, dt, m, k, n), func(b *testing.B) {
					ctx := backend.NewContext()
					inputs := []*tensor.Tensor{x, layer.Wgate}
					requested := append(layer.Params(), x)
					var ws *nn.SwiGLUWorkspace
					if kind == "Workspace" {
						cpu, _ := backend.Get(backend.CPU)
						var err error
						ws, err = nn.NewSwiGLUWorkspace(cpu, layer, m)
						if err != nil {
							b.Fatal(err)
						}
					}
					run := func() {
						switch kind {
						case "Workspace":
							if _, err := ws.Forward(x); err != nil {
								b.Fatal(err)
							}
							if _, _, _, _, err := ws.Backward(g, true); err != nil {
								b.Fatal(err)
							}
						case "MatMul":
							if _, err := backend.Execute(ctx, backend.OpMatMul, inputs, nil); err != nil {
								b.Fatal(err)
							}
						case "Forward":
							if _, err := layer.Forward(ctx, x); err != nil {
								b.Fatal(err)
							}
						case "Training":
							tape := autograd.NewTape()
							y, err := layer.Forward(tape.Context(), x)
							if err != nil {
								b.Fatal(err)
							}
							if err := tape.BackwardOnceGrad(y, g, requested); err != nil {
								b.Fatal(err)
							}
							for _, p := range requested {
								if tape.Grad(p) == nil {
									b.Fatal("missing SwiGLU gradient")
								}
							}
						}
					}
					run()
					b.ReportAllocs()
					for b.Loop() {
						run()
					}
				})
			}
		}
	}
}
