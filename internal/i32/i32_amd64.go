//go:build amd64

package i32

import "github.com/tphakala/simd/cpu"

// Minimum number of int32 pairs before the AVX kernel beats the scalar loop.
// AVX processes 8 pairs (8 int32 per 256-bit register) per iteration.
const minAVXElements = 8

// hasAVX gates the SIMD kernels. The interleave kernels use only AVX1
// instructions (VUNPCKLPS / VPERM2F128 / VSHUFPS), so AVX without AVX2 is
// sufficient. This checks the CPU feature explicitly rather than relying on
// length alone, so the package is safe on the (now rare) AVX-less amd64
// baseline.
var hasAVX = cpu.X86.AVX

func interleave2I32(dst, a, b []int32) {
	if hasAVX && len(a) >= minAVXElements {
		interleave2AVX(dst, a, b)
		return
	}
	interleave2Go(dst, a, b)
}

func deinterleave2I32(a, b, src []int32) {
	if hasAVX && len(a) >= minAVXElements {
		deinterleave2AVX(a, b, src)
		return
	}
	deinterleave2Go(a, b, src)
}

//go:noescape
func interleave2AVX(dst, a, b []int32)

//go:noescape
func deinterleave2AVX(a, b, src []int32)

// The arithmetic / decorrelation / fixed-predictor kernels operate on 256-bit
// integer lanes (VPADDD/VPSUBD/VPSRAD/...), which require AVX2 rather than the
// AVX1 that suffices for the float-shuffle interleave kernels above. They gate
// on AVX2 explicitly and fall back to the pure-Go reference otherwise.
var hasAVX2 = cpu.X86.AVX2

// hasRestoreSIMD gates lpcRestoreAVX2, which shifts with SARXQ and so needs BMI2
// on top of AVX2.
var hasRestoreSIMD = cpu.X86.AVX2 && cpu.X86.BMI2

// maxScalarRestoreOrder is the largest order LPCRestore routes to the pure-Go
// scalar kernels (lpc_small.go); higher orders run the AVX2 kernel. Tuned from
// BenchmarkLPCRestoreOrder and BenchmarkLPCRestoreSIMDOrder on an i5-7260U (min of
// 10 runs, ns per 1000 samples, scalar kernel / AVX2 kernel):
//
//	order  1: 1807 / 2896    order  5: 2327 / 2913    order  9: 3914 / 2853
//	order  2: 2271 / 2901    order  6: 2830 / 2910    order 10: 4563 / 2906
//	order  3: 2101 / 2902    order  7: 3166 / 2912
//	order  4: 2101 / 2843    order  8: 3651 / 2912
//
// The AVX2 kernel costs the same through order 12, so the scalar kernels win only
// while they have few taps to multiply. The cutover is the same for blocks of 4096
// samples.
const maxScalarRestoreOrder = 6

// maxScalarRestoreOrderNarrow is the largest order LPCRestoreNarrow routes to the
// int32 scalar kernels (lpc_small_narrow.go); higher orders run LPCRestore. Tuned
// from BenchmarkLPCRestoreNarrowOrder and BenchmarkLPCRestoreSIMDOrder on the same
// CPU (min of 10 runs, ns per 1000 samples, int32 kernel / AVX2 kernel):
//
//	order  1: 1490 / 2896    order  5: 2204 / 2913    order  9: 3982 / 2853
//	order  2: 1884 / 2901    order  6: 2673 / 2910    order 10: 4492 / 2906
//	order  3: 1875 / 2902    order  7: 3050 / 2912    order 11: 4852 / 2898
//	order  4: 1832 / 2843    order  8: 3547 / 2912    order 12: 5359 / 2887
//
// It equals maxScalarRestoreOrder, so on a CPU without AVX2 or BMI2 order 7 runs
// the int64 scalar kernel, which is about 4% slower there than the int32 one.
const maxScalarRestoreOrderNarrow = 6

func addI32(dst, a, b []int32) {
	if hasAVX2 && len(dst) >= minAVXElements {
		addAVX2(dst, a, b)
		return
	}
	addGo(dst, a, b)
}

func subI32(dst, a, b []int32) {
	if hasAVX2 && len(dst) >= minAVXElements {
		subAVX2(dst, a, b)
		return
	}
	subGo(dst, a, b)
}

func midSideEncodeI32(mid, side, left, right []int32) {
	if hasAVX2 && len(mid) >= minAVXElements {
		midSideEncodeAVX2(mid, side, left, right)
		return
	}
	midSideEncodeGo(mid, side, left, right)
}

func midSideDecodeI32(left, right, mid, side []int32) {
	if hasAVX2 && len(left) >= minAVXElements {
		midSideDecodeAVX2(left, right, mid, side)
		return
	}
	midSideDecodeGo(left, right, mid, side)
}

func diff1I32(dst, src []int32) {
	if hasAVX2 && len(dst) >= minAVXElements {
		diff1AVX2(dst, src)
		return
	}
	diff1Go(dst, src)
}

func diff2I32(dst, src []int32) {
	if hasAVX2 && len(dst) >= minAVXElements {
		diff2AVX2(dst, src)
		return
	}
	diff2Go(dst, src)
}

func diff3I32(dst, src []int32) {
	if hasAVX2 && len(dst) >= minAVXElements {
		diff3AVX2(dst, src)
		return
	}
	diff3Go(dst, src)
}

func diff4I32(dst, src []int32) {
	if hasAVX2 && len(dst) >= minAVXElements {
		diff4AVX2(dst, src)
		return
	}
	diff4Go(dst, src)
}

//go:noescape
func addAVX2(dst, a, b []int32)

//go:noescape
func subAVX2(dst, a, b []int32)

//go:noescape
func midSideEncodeAVX2(mid, side, left, right []int32)

//go:noescape
func midSideDecodeAVX2(left, right, mid, side []int32)

func cumsumI32(a []int32) {
	if hasAVX2 && len(a) >= minAVXElements {
		cumsumAVX2(a)
		return
	}
	cumsumGo(a)
}

//go:noescape
func cumsumAVX2(a []int32)

//go:noescape
func diff1AVX2(dst, src []int32)

//go:noescape
func diff2AVX2(dst, src []int32)

//go:noescape
func diff3AVX2(dst, src []int32)

//go:noescape
func diff4AVX2(dst, src []int32)

// lpcResidualEncodeI32 dispatches the quantized-LPC encode FIR. The kernel
// vectorizes across output samples and accumulates the prediction in int64, so
// it gates on AVX2 (VPMULDQ widening multiply) and needs at least one full
// 8-output block past the warm-up.
func lpcResidualEncodeI32(res, samples, coeffs []int32, shift uint) {
	if hasAVX2 && len(res)-len(coeffs) >= minAVXElements {
		lpcResidualEncodeAVX2(res, samples, coeffs, shift)
		return
	}
	lpcResidualEncodeGo(res, samples, coeffs, shift)
}

//go:noescape
func lpcResidualEncodeAVX2(res, samples, coeffs []int32, shift uint)

// restoreSIMDLanes is the number of taps lpcRestoreAVX2 sums per vector.
const restoreSIMDLanes = 8

//go:noescape
func lpcRestoreAVX2(out, residual *int32, n int, coeffs *[restoreScalarTaps]int64, rcoeffs *[maxLPCRestoreOrder]int32, groups int, shift uint)

func lpcRestoreKernel(out, residual *int32, n int, coeffs *[restoreScalarTaps]int64, rcoeffs *[maxLPCRestoreOrder]int32, groups int, shift uint) {
	lpcRestoreAVX2(out, residual, n, coeffs, rcoeffs, groups, shift)
}

// riceSumsI32 dispatches the Rice per-parameter unary-bit sums. The AVX2 kernel
// always writes the full riceParamCount (15) FLAC sums, so it is used only for
// that width; other widths and short inputs use the pure-Go reference.
func riceSumsI32(sums []uint64, res []int32) {
	if hasAVX2 && len(sums) == riceParamCount && len(res) >= minAVXElements {
		riceSumsAVX2(sums, res)
		return
	}
	riceSumsGo(sums, res)
}

// zigzagSumI32 dispatches the residual zigzag-fold sum (RiceSums' k=0 column).
// The AVX2 kernel widens to int64 lanes; it gates on AVX2 and at least one full
// 8-element block, falling back to the pure-Go reference otherwise.
func zigzagSumI32(res []int32) uint64 {
	if hasAVX2 && len(res) >= minAVXElements {
		return zigzagSumAVX2(res)
	}
	return zigzagSumGo(res)
}

//go:noescape
func zigzagSumAVX2(res []int32) uint64

// fixedAbsSumsI32 dispatches the five fixed-predictor residual abs-sums. The
// AVX2 kernel computes the order-0..4 finite differences in int64 lanes via a
// windowed sign-extending cascade, so it gates on AVX2 and at least one full
// 8-element block (the kernel handles the first 4 warm-up samples and the tail
// scalar). Shorter inputs use the pure-Go reference.
func fixedAbsSumsI32(src []int32, sums *[5]uint64) {
	if hasAVX2 && len(src) >= minAVXElements {
		fixedAbsSumsAVX2(src, sums)
		return
	}
	fixedAbsSumsGo(src, sums)
}

//go:noescape
func fixedAbsSumsAVX2(src []int32, sums *[5]uint64)

//go:noescape
func riceSumsAVX2(sums []uint64, res []int32)

// riceSumsWideI32 dispatches the FLAC 5-bit Rice sums (len(sums) ==
// riceMaxParam5+1 = 31). The AVX2 path reuses the 15-wide kernel for columns
// 0..14 and a high kernel for columns 15..30, so the whole range is vectorized
// instead of falling to the scalar tail; both gate on AVX2 and one full block.
func riceSumsWideI32(sums []uint64, res []int32) {
	// The exact-width gate mirrors riceSumsI32: riceSumsHighAVX2 is a fixed
	// 16-column writer, so only dispatch it when sums is the full 31-wide slice;
	// any other length goes to the pure-Go reference (which handles all widths).
	if hasAVX2 && len(sums) == riceMaxParam5+1 && len(res) >= minAVXElements {
		riceSumsAVX2(sums[:riceParamCount], res)     // columns 0..14
		riceSumsHighAVX2(sums[riceParamCount:], res) // columns 15..30
		return
	}
	riceSumsGo(sums, res)
}

//go:noescape
func riceSumsHighAVX2(sums []uint64, res []int32)

// minMaxI32 dispatches the signed int32 min/max reduction. The AVX2 kernel does
// the reduction in 8-wide VPMINSD/VPMAXSD lanes with a scalar tail, so it gates
// on AVX2 and at least one full 8-element block; shorter slices use the pure-Go
// reference. res is non-empty (the public MinMax guards the empty case).
func minMaxI32(res []int32) (minVal, maxVal int32) {
	if hasAVX2 && len(res) >= minAVXElements {
		return minMaxAVX2(res)
	}
	return minMaxGo(res)
}

//go:noescape
func minMaxAVX2(res []int32) (minVal, maxVal int32)
