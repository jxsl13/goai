//go:build !arm64

package deltarule

func (a rule[T]) quad() bool                                                                { return false }
func (a rule[T]) forward4(out []T, parallel scheduler)                                      {}
func (a rule[T]) boundaries4(states, adjoints, g []T, blocks, span int, parallel scheduler) {}

func (a rule[T]) gradient(ds, cur, prev, g, writes, errors, dv, db, da []T, query, writeKey, readKey []float64, i, t, r int) {
}
