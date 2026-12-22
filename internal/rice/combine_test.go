package rice

import (
	"bytes"
	"slices"
	"testing"

	"github.com/tphakala/go-flac/internal/bitio"
)

// TestWritePlannedRoundTrip drives WritePlanned with hand-built single-partition
// plans so both paths of bitio.WriteRice, a code that fits one register and the
// fallback for a longer one, are hit deterministically, regardless of how the
// planner would have chosen the parameter.
func TestWritePlannedRoundTrip(t *testing.T) {
	cases := []struct {
		name  string
		res   []int32
		param int
	}{
		// k>0, quotients tiny: every code fits the register.
		{"smallQuotient", []int32{0, 1, -1, 2, -2, 3, -3, 4}, 3},
		// k=0 with a value whose zigzag quotient (200) is above the limit of 63,
		// forcing the fallback for that residual.
		{"largeQuotient", []int32{0, 1, -1, 100, -100, 0, 2, -2}, 0},
		// The largest positive residual at a large parameter: a small quotient (q=3
		// at k=30) in a code of 34 bits, wider than 32.
		{"wideValue", []int32{0, 1, -1, 1<<31 - 1, -2, 0, 2, -2}, 30},
	}
	for _, c := range cases {
		wide := make([]int64, len(c.res))
		for i, r := range c.res {
			wide[i] = int64(r)
		}
		t.Run(c.name+"/int32", func(t *testing.T) { checkWritePlanned(t, c.res, c.param) })
		t.Run(c.name+"/int64", func(t *testing.T) { checkWritePlanned(t, wide, c.param) })
	}
}

func checkWritePlanned[T Sample](t *testing.T, res []T, param int) {
	t.Helper()
	bw := bitio.NewWriter()
	WritePlanned(bw, res, 0, len(res), []PartPlan{{param: param}}, 5)
	bw.AlignByte()

	got := make([]T, len(res))
	if err := DecodeResidual(bitio.NewReader(bytes.NewReader(bw.Bytes())), got, len(res), 0); err != nil {
		t.Fatalf("DecodeResidual: %v", err)
	}
	if !slices.Equal(got, res) {
		t.Fatalf("decoded %d, want %d", got, res)
	}
}
