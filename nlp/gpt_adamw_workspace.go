package nlp

import (
	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/tensor"
)

type gptAdamWWorkspaceProvider interface {
	GPTAdamWWorkspaceBackend(tensor.Allocator) backend.Backend
}

// A workspace belongs to one fixed-shape training session. Once the optimizer
// consumes the gradients, no slice allocated here may survive into another
// step. The session returns its scalar loss in ordinary storage.
type gptAdamWWorkspace struct {
	ctx *backend.Context
	f32Workspace
}
