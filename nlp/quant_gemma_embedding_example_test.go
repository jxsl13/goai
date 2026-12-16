package nlp_test

import (
	"fmt"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/internal/testutil"
	"github.com/jxsl13/goai/nlp"
)

func ExampleQuantEmbeddingModel() {
	raw := testutil.GemmaEmbeddingFixture()
	model, err := nlp.QuantGemmaEmbeddingFromGGUF(raw)
	if err != nil {
		panic(err)
	}
	defer model.Close()
	states, err := model.Forward(backend.NewContext().WithBackend(backend.Reference()), []int{2, 7, 1})
	if err != nil {
		panic(err)
	}
	fmt.Println(model.ContextLength(), states.Shape())
	// Output: 128 (3, 128)
}
