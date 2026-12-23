//go:build arm64

package i32

import "github.com/tphakala/simd/cpu"

// NEON processes 4 int32 values (one .4S register) per iteration.
const minNEONElements = 4

var hasNEON = cpu.ARM64.NEON

func addI32(dst, a, b []int32) {
	if hasNEON && len(dst) >= minNEONElements {
		addNEON(dst, a, b)
		return
	}
	addGo(dst, a, b)
}

func subI32(dst, a, b []int32) {
	if hasNEON && len(dst) >= minNEONElements {
		subNEON(dst, a, b)
		return
	}
	subGo(dst, a, b)
}

func midSideEncodeI32(mid, side, left, right []int32) {
	if hasNEON && len(mid) >= minNEONElements {
		midSideEncodeNEON(mid, side, left, right)
		return
	}
	midSideEncodeGo(mid, side, left, right)
}

func midSideDecodeI32(left, right, mid, side []int32) {
	if hasNEON && len(left) >= minNEONElements {
		midSideDecodeNEON(left, right, mid, side)
		return
	}
	midSideDecodeGo(left, right, mid, side)
}

func diff1I32(dst, src []int32) {
	if hasNEON && len(dst) >= minNEONElements {
		diff1NEON(dst, src)
		return
	}
	diff1Go(dst, src)
}

func diff2I32(dst, src []int32) {
	if hasNEON && len(dst) >= minNEONElements {
		diff2NEON(dst, src)
		return
	}
	diff2Go(dst, src)
}

func diff3I32(dst, src []int32) {
	if hasNEON && len(dst) >= minNEONElements {
		diff3NEON(dst, src)
		return
	}
	diff3Go(dst, src)
}

func diff4I32(dst, src []int32) {
	if hasNEON && len(dst) >= minNEONElements {
		diff4NEON(dst, src)
		return
	}
	diff4Go(dst, src)
}

//go:noescape
func addNEON(dst, a, b []int32)

//go:noescape
func subNEON(dst, a, b []int32)

//go:noescape
func midSideEncodeNEON(mid, side, left, right []int32)

//go:noescape
func midSideDecodeNEON(left, right, mid, side []int32)

func cumsumI32(a []int32) {
	if hasNEON && len(a) >= minNEONElements {
		cumsumNEON(a)
		return
	}
	cumsumGo(a)
}

//go:noescape
func cumsumNEON(a []int32)

//go:noescape
func diff1NEON(dst, src []int32)

//go:noescape
func diff2NEON(dst, src []int32)

//go:noescape
func diff3NEON(dst, src []int32)

//go:noescape
func diff4NEON(dst, src []int32)

// hasRestoreSIMD gates lpcRestoreNEON.
var hasRestoreSIMD = hasNEON

// maxScalarRestoreOrder is the largest order LPCRestore routes to the pure-Go
// scalar kernels (lpc_small.go). It is 0: the NEON kernel serves every order. Tuned
// from BenchmarkLPCRestoreOrder and BenchmarkLPCRestoreSIMDOrder on a Raspberry Pi
// 5 (min of 10 runs, ns per 1000 samples, scalar kernel / NEON kernel):
//
//	order  1: 2995 / 2841    order  5: 6238 / 2881    order  9: 11181 / 3251
//	order  2: 3122 / 2875    order  6: 7476 / 2855    order 10: 12408 / 3242
//	order  3: 3761 / 2856    order  7: 8714 / 2821
//	order  4: 4999 / 2883    order  8: 9946 / 2860
const maxScalarRestoreOrder = 0

// maxScalarRestoreOrderNarrow is the largest order LPCRestoreNarrow routes to the
// int32 scalar kernels (lpc_small_narrow.go); higher orders run LPCRestore. Tuned
// from BenchmarkLPCRestoreNarrowOrder and BenchmarkLPCRestoreSIMDOrder on a
// Raspberry Pi 5 (min of 10 runs, ns per 1000 samples, int32 kernel / NEON kernel):
//
//	order  1: 2241 / 2841    order  5: 2319 / 2881    order  9: 3753 / 3251
//	order  2: 2195 / 2875    order  6: 2928 / 2855    order 10: 4162 / 3242
//	order  3: 2200 / 2856    order  7: 2990 / 2821    order 11: 4577 / 3189
//	order  4: 2125 / 2883    order  8: 3338 / 2860    order 12: 4975 / 3153
//
// Order 6 is the closest call: 2.5% here and 3.8% at 4096 samples.
//
// DOTPROD stands for the core generation: the cores without it that were measured, the
// Cortex-A53 (Raspberry Pi 3) and the Cortex-A72 (Raspberry Pi 4), take much longer for the
// NEON kernel's multiplies. Cortex-A53, the same columns:
//
//	order  5: 13767 / 20028    order  8: 18018 / 19945    order 11: 25853 / 24646
//	order  6: 14473 / 20025    order  9: 20890 / 24676    order 12: 30117 / 24552
//	order  7: 17341 / 20016    order 10: 21596 / 24667
//
// Cortex-A72:
//
//	order  5: 3938 / 6105    order  8: 5606 / 6063    order 11: 8894 / 7484
//	order  6: 4513 / 6101    order  9: 6169 / 7524    order 12: 10033 / 7464
//	order  7: 5062 / 6088    order 10: 7272 / 7508
//
// A CPU whose features cannot be detected gets the value for older cores, which costs time
// but not correctness.
var maxScalarRestoreOrderNarrow = func() int {
	if cpu.ARM64.DOTPROD {
		return narrowOrderDOTPROD
	}
	return narrowOrderOlder
}()

const (
	narrowOrderDOTPROD = 5
	narrowOrderOlder   = 10
)

// A routing ceiling above what lpcRestoreGoNarrow handles would not compile.
const (
	_ = uint(maxLPCRestoreOrder - narrowOrderDOTPROD)
	_ = uint(maxLPCRestoreOrder - narrowOrderOlder)
)

// lpcResidualBlock is the number of outputs lpcResidualEncodeNEON computes at a time.
const lpcResidualBlock = 8

// lpcResidualEncodeI32 dispatches the quantized-LPC encode FIR.
func lpcResidualEncodeI32(res, samples, coeffs []int32, shift uint) {
	// The kernel takes its taps in groups of 4. It starts where the padded order has its
	// whole history, and the outputs in front of that run Go with the warm-up.
	head := (len(coeffs) + 3) &^ 3
	if !hasNEON || len(coeffs) > maxLPCRestoreOrder || len(res)-head < lpcResidualBlock {
		lpcResidualEncodeGo(res, samples, coeffs, shift)
		return
	}
	lpcResidualEncodeGo(res[:head], samples[:head], coeffs, shift)
	var padded [maxLPCRestoreOrder]int32
	copy(padded[:], coeffs)
	lpcResidualEncodeNEON(&res[head], &samples[head], len(res)-head, &padded, head/4, shift)
}

// lpcResidualEncodeNEON writes the n residuals from *res on, for n of at least 8:
//
//	res[i] = samples[i] - int32((sum of coeffs[j]*samples[i-1-j] for j < 4*groups) >> shift)
//
// res and samples point at the first output, and 4*groups samples have to exist in front of
// *samples. Coefficients from the order on are 0. groups is 1..8 and shift 0..63. It works in
// blocks of 8 outputs, and the last block overlaps the one before it, so res must not overlap
// samples.
//
//go:noescape
func lpcResidualEncodeNEON(res, samples *int32, n int, coeffs *[maxLPCRestoreOrder]int32, groups int, shift uint)

// restoreSIMDLanes is the number of taps lpcRestoreNEON sums per vector.
const restoreSIMDLanes = 4

//go:noescape
func lpcRestoreNEON(out, residual *int32, n int, coeffs *[restoreScalarTaps]int64, rcoeffs *[maxLPCRestoreOrder]int32, groups int, shift uint)

func lpcRestoreKernel(out, residual *int32, n int, coeffs *[restoreScalarTaps]int64, rcoeffs *[maxLPCRestoreOrder]int32, groups int, shift uint) {
	lpcRestoreNEON(out, residual, n, coeffs, rcoeffs, groups, shift)
}

// zigzagSumMaxI32 dispatches the zigzag sum and maximum; inputs shorter than one
// vector use the pure-Go reference.
func zigzagSumMaxI32(res []int32) (sum uint64, maxU uint32) {
	if hasNEON && len(res) >= minNEONElements {
		return zigzagSumMaxNEON(res)
	}
	return zigzagSumMaxGo(res)
}

//go:noescape
func zigzagSumMaxNEON(res []int32) (sum uint64, maxU uint32)

// riceSums8I32 dispatches the eight Rice cost columns; inputs shorter than one
// vector use the pure-Go reference. RiceSums8 has checked that the totals fit the
// kernel's 32-bit lanes.
func riceSums8I32(sums *[8]uint64, res []int32, kLo uint) {
	if hasNEON && len(res) >= minNEONElements {
		riceSums8NEON(sums, res, kLo)
		return
	}
	riceSums8Go(sums, res, kLo)
}

//go:noescape
func riceSums8NEON(sums *[8]uint64, res []int32, kLo uint)

// fixedAbsSumsI32 dispatches the five fixed-predictor residual abs-sums.
func fixedAbsSumsI32(src []int32, sums *[5]uint64) {
	if hasNEON && len(src) >= fixedAbsMinLen {
		fixedAbsSumsSIMD(src, sums)
		return
	}
	fixedAbsSumsGo(src, sums)
}

func fixedAbsSumsKernel(src []int32, sums *[5]uint64) (orAbs uint32) {
	return fixedAbsSums32NEON(src, sums)
}

// fixedAbsSums32NEON adds the magnitudes of the differences of orders 0..4 at src[4:] to sums,
// which it overwrites. src[:4] is only read as history. len(src)-4 is a multiple of 8 and at
// least 8. The sums run in 32-bit lanes that are widened after 8 additions, the most that fit:
// with every |x| below 1<<25 a 4th difference is at most 16*(1<<25-1).
//
// orAbs is at least 1<<25 exactly when some |src[i]| with i >= 4 is. The sums are then
// worthless.
//
//go:noescape
func fixedAbsSums32NEON(src []int32, sums *[5]uint64) (orAbs uint32)

// minMaxI32 dispatches the signed int32 min/max reduction. The NEON kernel does
// the reduction in 4-wide SMIN/SMAX lanes with a single-instruction SMINV/SMAXV
// across-vector fold and a scalar tail, so it gates on NEON and at least one full
// 4-element block; shorter slices use the pure-Go reference. res is non-empty
// (the public MinMax guards the empty case).
func minMaxI32(res []int32) (minVal, maxVal int32) {
	if hasNEON && len(res) >= minNEONElements {
		return minMaxNEON(res)
	}
	return minMaxGo(res)
}

//go:noescape
func minMaxNEON(res []int32) (minVal, maxVal int32)
