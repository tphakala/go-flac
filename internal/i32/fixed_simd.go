//go:build amd64 || arm64

package i32

const (
	// fixedAbsMinLen is the shortest input fixedAbsSumsSIMD takes. The four
	// warm-up samples and the tail are scalar work, so little is left to vectorize
	// below it.
	fixedAbsMinLen = 16

	// fixedAbsLimit bounds the sample magnitudes the kernels handle: with every
	// |x| below it, no difference or partial sum leaves its 32-bit lane (see
	// fixedAbsSums32AVX2 and fixedAbsSums32NEON: the bound is tight in both).
	fixedAbsLimit = 1 << 25
)

// fixedAbsSumsSIMD is fixedAbsSumsGo for len(src) >= fixedAbsMinLen. The kernel
// covers src[4:body] in 32-bit lanes and reports how large the samples were; the
// frame encoder's int32 path stays within 25-bit samples, and anything louder is
// redone in 64 bits.
func fixedAbsSumsSIMD(src []int32, sums *[5]uint64) {
	body := 4 + (len(src)-4)&^7
	orAbs := fixedAbsSumsKernel(src[:body], sums)
	// The kernel reads the warm-up samples only as history, so check them here.
	for _, v := range src[:4] {
		orAbs |= uint32(absU64(int64(v)))
	}
	if orAbs >= fixedAbsLimit {
		fixedAbsSumsGo(src, sums)
		return
	}
	var warmup [5]uint64
	fixedAbsSumsGo(src[:4], &warmup)
	for order, s := range warmup {
		sums[order] += s
	}
	for i := body; i < len(src); i++ {
		a, b, c, d, e := int64(src[i]), int64(src[i-1]), int64(src[i-2]), int64(src[i-3]), int64(src[i-4])
		sums[0] += absU64(a)
		sums[1] += absU64(a - b)
		sums[2] += absU64(a - 2*b + c)
		sums[3] += absU64(a - 3*b + 3*c - d)
		sums[4] += absU64(a - 4*b + 6*c - 4*d + e)
	}
}
