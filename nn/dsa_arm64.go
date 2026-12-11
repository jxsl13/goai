package nn

//go:noescape
func dsaRankTilesNeon(query, packed, weights *float64, out *dsaRank, headWidth, heads, tiles int)

func init() {
	dsaRankTiles = func(candidates []dsaRank, query, packed, weights []float64, headWidth int) {
		dsaRankTilesNeon(&query[0], &packed[0], &weights[0], &candidates[0],
			headWidth, len(weights), len(candidates)/dsaPackedRows)
	}
}
