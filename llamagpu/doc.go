// Package llamagpu keeps the original import path for GoAI's GPU inference API.
//
// In plain terms, existing programs can keep their imports during migration.
// Further reading: the package documentation and examples in [github.com/jxsl13/goai/nlp/gpu].
//
// Deprecated: use [github.com/jxsl13/goai/nlp/gpu]. The legacy constructors
// retain their original backend selection, build constraints and result types.
// For new programs, import the root goai package for driver registration.
package llamagpu
