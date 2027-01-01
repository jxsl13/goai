package classic

import "testing"

func olsCSR(rows [][]float64) CSR {
	x := CSR{Cols: len(rows[0]), RowPtr: make([]int, len(rows)+1)}
	for i, row := range rows {
		for j, v := range row {
			if v != 0 {
				x.ColInd = append(x.ColInd, j)
				x.Values = append(x.Values, v)
			}
		}
		x.RowPtr[i+1] = len(x.Values)
	}
	return x
}

func BenchmarkOLSCSR(b *testing.B) {
	for _, tc := range olsSparseCases {
		x, y, q := tc.data()
		train, query := olsCSR(x), olsCSR(q)
		var m LinearRegression
		if err := m.FitCSR(train, y); err != nil {
			b.Fatal(err)
		}
		b.Run(tc.name+"/fit", func(b *testing.B) {
			for b.Loop() {
				if err := m.FitCSR(train, y); err != nil {
					b.Fatal(err)
				}
			}
		})
		b.Run(tc.name+"/predict", func(b *testing.B) {
			for b.Loop() {
				if _, err := m.PredictCSR(query); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}

func TestExportOLSCSR(t *testing.T) { exportOLS(t, olsSparseCases, true) }
