package classic

import (
	"math"
	"slices"
	"testing"
)

func TestPRESSMatchesQR(t *testing.T) {
	for _, c := range append(slices.Clone(pressCases), pressCase{"pairs", 135, 2}, pressCase{"tail", 137, 7}, pressCase{"boundary", 4099, pressMax}) {
		x, y := c.data()
		want, err := pressQR(x, y, c.d)
		if err != nil {
			t.Fatal(err)
		}
		fast := pressGram(x, y, c.d)
		fallback := c.name == "offset" || c.name == "correlated" || c.name == "leverage"
		if (fast == nil) != fallback && c.name != "tiny" {
			t.Fatalf("%s fallback=%t", c.name, fast == nil)
		}
		got, err := new(LinearRegression).LeaveOneOut(x, y)
		if err != nil {
			t.Fatal(err)
		}
		if fallback && !slices.Equal(got, want) {
			t.Fatalf("%s missed QR fallback", c.name)
		}
		for i, v := range got {
			if !(math.Abs(v-want[i]) <= 1e-9) {
				t.Fatalf("%s row %d got %.17g want %.17g", c.name, i, v, want[i])
			}
		}
	}
}

func TestPRESSRefit(t *testing.T) {
	c := pressCase{"scaled", 257, 11}
	x, y := c.data()
	for i := range x {
		x[i][1] *= 3
		x[i][2] += .5
		y[i] += 1e9
	}
	got, err := new(LinearRegression).LeaveOneOut(x, y)
	if err != nil {
		t.Fatal(err)
	}
	if pressGram(x, y, c.d) == nil {
		t.Fatal("unexpected fallback")
	}
	for i := range x {
		m := new(LinearRegression)
		if err := m.Fit(without(x, i), without(y, i)); err != nil {
			t.Fatal(err)
		}
		pred, err := m.Predict(x[i : i+1])
		if err != nil {
			t.Fatal(err)
		}
		if !(math.Abs(got[i]-pred[0]) < 1e-5) {
			t.Fatalf("row %d: %g vs %g", i, got[i], pred[0])
		}
	}
}

func TestPRESSRankLoss(t *testing.T) {
	for _, mode := range []string{"dependent", "constant", "essential", "infinite"} {
		c := pressCase{"rank", 513, 16}
		x, y := c.data()
		for i, row := range x {
			switch mode {
			case "dependent":
				row[4] = row[0] + row[1]
			case "constant":
				row[3] = .1
			case "essential":
				row[2] = 0
				if i == 4 {
					row[2] = 1
				}
			case "infinite":
				if i == 8 {
					row[0] = math.Inf(1)
				}
			}
		}
		if pressGram(x, y, c.d) != nil {
			t.Fatalf("%s accepted unsafe solve", mode)
		}
		if _, err := new(LinearRegression).LeaveOneOut(x, y); err == nil {
			t.Fatalf("%s missed rank loss", mode)
		}
	}
}
