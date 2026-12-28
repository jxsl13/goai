//go:build darwin && cgo

package metal

import (
	"slices"
	"testing"

	"github.com/jxsl13/goai/backend"
)

func TestIQRouteTable(t *testing.T) {
	routes := make([][]backend.ExpertToken, 3)
	for i := range 9 {
		routes[1] = append(routes[1], backend.ExpertToken{Row: 2 * i})
	}
	routes[2] = []backend.ExpertToken{{Row: 3}, {Row: 5}}
	table, tiles, err := iqRouteTable(routes, 96, 11, true)
	want := []uint32{1, 0, 8, 0, 2, 4, 6, 8, 10, 12, 14, 1, 8, 1, 16, 16, 16, 16, 16, 16, 16, 16, 2, 9, 2, 3, 5, 5, 5, 5, 5, 5, 5}
	if err != nil || tiles != 3 || !slices.Equal(table, want) {
		t.Fatalf("tiled table %v, tiles %d, err %v", table, tiles, err)
	}
	for _, tc := range []struct {
		rows  int
		tiled bool
	}{{95, true}, {96, false}} {
		table, tiles, err = iqRouteTable(routes, tc.rows, 11, tc.tiled)
		if err != nil || tiles != 0 || len(table) != 22 || !slices.Equal(table[18:], []uint32{2, 3, 2, 5}) {
			t.Fatalf("indexed table %v, tiles %d, err %v", table, tiles, err)
		}
	}
	routes[1] = routes[1][:1]
	if _, tiles, err := iqRouteTable(routes, 96, 3, true); err != nil || tiles != 0 {
		t.Fatal("sparse routes should use indexed projection")
	}
	routes[1] = append(routes[1], backend.ExpertToken{Row: 96})
	if _, _, err := iqRouteTable(routes, 96, 4, true); err == nil {
		t.Fatal("accepted out-of-range tile input")
	}
}
