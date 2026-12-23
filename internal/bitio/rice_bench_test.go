package bitio

import (
	"bytes"
	"fmt"
	"math"
	"math/rand/v2"
	"testing"
)

// benchRiceParams covers every loop of the kernels. Recordings of birds sit at k 2 and 3,
// 16-bit music at 4 to 7 and 24-bit music at 14 and 15.
var benchRiceParams = []uint{2, 6, 10, 15, 20, 24}

// benchResiduals returns n Laplacian residuals for which k is the cheapest parameter.
func benchResiduals(n int, k uint) []int32 {
	rng := rand.New(rand.NewPCG(1, uint64(k)))
	res := make([]int32, n)
	for i := range res {
		v := rng.ExpFloat64() * math.Ldexp(0.55, int(k))
		if rng.Uint32()&1 != 0 {
			v = -v
		}
		res[i] = int32(math.Round(v))
	}
	return res
}

func BenchmarkReadRice(b *testing.B) {
	const n = 4096
	for _, k := range benchRiceParams {
		b.Run(fmt.Sprintf("k%d", k), func(b *testing.B) {
			w := NewWriter()
			WriteRice(w, benchResiduals(n, k), k)
			w.WriteBits(0, 57)
			w.AlignByte()
			src := bytes.NewReader(w.Bytes())
			r := NewReaderSize(src, 64<<10)
			dst := make([]int32, n)
			for b.Loop() {
				src.Reset(w.Bytes())
				r.Reset(src)
				if _, err := ReadRice(r, dst, k); err != nil {
					b.Fatal(err)
				}
			}
			b.ReportMetric(float64(b.Elapsed().Nanoseconds())/float64(b.N)/n, "ns/sym")
		})
	}
}

func BenchmarkWriteRice(b *testing.B) {
	const n = 4096
	for _, k := range benchRiceParams {
		b.Run(fmt.Sprintf("k%d", k), func(b *testing.B) {
			res := benchResiduals(n, k)
			w := NewWriter()
			w.Grow(8 * n)
			for b.Loop() {
				w.Reset()
				WriteRice(w, res, k)
			}
			b.ReportMetric(float64(b.Elapsed().Nanoseconds())/float64(b.N)/n, "ns/sym")
		})
	}
}
