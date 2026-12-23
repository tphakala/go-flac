package lpc

import (
	"math"
	"math/big"
	"math/rand"
	"testing"

	"github.com/tphakala/simd/f64"
)

// mulRounded and addRounded round their result to float64 on its own, whatever the
// compiler does around the call: a big.Float has the precision of the float64s it is
// made from.
func mulRounded(a, b float64) float64 {
	z, _ := new(big.Float).Mul(big.NewFloat(a), big.NewFloat(b)).Float64()
	return z
}

func addRounded(a, b float64) float64 {
	z, _ := new(big.Float).Add(big.NewFloat(a), big.NewFloat(b)).Float64()
	return z
}

// levinsonRounded is the recursion of levinsonInto in mulRounded and addRounded. It
// returns the predictor row and the error of every order from 1 on.
func levinsonRounded(autoc []float64, maxOrder int) (rows [][]float64, errs []float64) {
	coef, err := make([]float64, maxOrder), autoc[0]
	for i := range maxOrder {
		r := -autoc[i+1]
		for j := range i {
			r = addRounded(r, -mulRounded(coef[j], autoc[i-j]))
		}
		r /= err

		next, row := make([]float64, maxOrder), make([]float64, i+1)
		for j := range i {
			next[j] = addRounded(coef[j], mulRounded(r, coef[i-1-j]))
		}
		next[i] = r
		coef = next
		err = mulRounded(err, addRounded(1, -mulRounded(r, r)))

		for j := range row {
			row[j] = -coef[j]
		}
		rows, errs = append(rows, row), append(errs, err)
	}
	return rows, errs
}

// TestLevinsonRoundsEveryProduct pins that no product in the recursion is fused with the
// sum it goes into. On platforms where the compiler fuses a bare product, such as arm64,
// one fails here; the encoder would write other frames there than on amd64.
func TestLevinsonRoundsEveryProduct(t *testing.T) {
	const maxOrder = 12
	rng := rand.New(rand.NewSource(1))
	x, window := make([]float64, 576), TukeyWindow(576, 0.5)
	autoc := make([]float64, maxOrder+1)
	for range 50 {
		walk := 0.0
		for i := range x {
			walk += rng.NormFloat64()
			x[i] = math.Round(1000*walk) * window[i]
		}
		f64.Autocorrelate(autoc, x, maxOrder)

		rows, errs, n := levinson(autoc, maxOrder)
		if n != maxOrder {
			t.Fatalf("the recursion stopped at order %d", n)
		}
		wantRows, wantErrs := levinsonRounded(autoc, maxOrder)
		for i, wantRow := range wantRows {
			order := i + 1
			if errs[order] != wantErrs[i] {
				t.Fatalf("order %d: error %v, want %v", order, errs[order], wantErrs[i])
			}
			for j, want := range wantRow {
				if rows[order][j] != want {
					t.Fatalf("order %d: coefficient %d is %v, want %v", order, j, rows[order][j], want)
				}
			}
		}
	}
}
