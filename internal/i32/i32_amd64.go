//go:build amd64

package i32

import "github.com/tphakala/simd/cpu"

// Minimum number of int32 values before an AVX2 kernel beats the scalar loop: one
// 256-bit register holds 8.
const minAVXElements = 8

// hasAVX2 gates the kernels, which operate on 256-bit integer lanes
// (VPADDD/VPSUBD/VPSRAD/...). Without it the pure-Go reference runs.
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

// A routing ceiling above what lpcRestoreGoNarrow handles would not compile.
const _ = uint(maxLPCRestoreOrder - maxScalarRestoreOrderNarrow)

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

const (
	// lpcResidualBlock is the number of outputs lpcResidualEncodeAVX2 computes at a time.
	lpcResidualBlock = 16

	// maxLPCResidualShift is the largest shift lpcResidualEncodeAVX2 takes: it shifts the
	// sums of the odd lanes left by 32-shift. FLAC never goes above 15.
	maxLPCResidualShift = 32
)

// lpcResidualEncodeI32 dispatches the quantized-LPC encode FIR.
func lpcResidualEncodeI32(res, samples, coeffs []int32, shift uint) {
	if hasAVX2 && len(res)-len(coeffs) >= lpcResidualBlock && shift <= maxLPCResidualShift {
		lpcResidualEncodeAVX2(res, samples, coeffs, shift)
		return
	}
	lpcResidualEncodeGo(res, samples, coeffs, shift)
}

// lpcResidualEncodeAVX2 is lpcResidualEncodeGo for at least 16 outputs, len(res)-len(coeffs),
// and a shift of at most 32. It takes any order from 1 and any coefficients and samples; the
// sums wrap in int64. It works in blocks of 16 outputs, and the last block overlaps the one
// before it, so res must not overlap samples.
//
//go:noescape
func lpcResidualEncodeAVX2(res, samples, coeffs []int32, shift uint)

// restoreSIMDLanes is the number of taps lpcRestoreAVX2 sums per vector.
const restoreSIMDLanes = 8

//go:noescape
func lpcRestoreAVX2(out, residual *int32, n int, coeffs *[restoreScalarTaps]int64, rcoeffs *[maxLPCRestoreOrder]int32, groups int, shift uint)

func lpcRestoreKernel(out, residual *int32, n int, coeffs *[restoreScalarTaps]int64, rcoeffs *[maxLPCRestoreOrder]int32, groups int, shift uint) {
	lpcRestoreAVX2(out, residual, n, coeffs, rcoeffs, groups, shift)
}

// zigzagSumMaxI32 dispatches the zigzag sum and maximum; inputs shorter than one
// vector use the pure-Go reference.
func zigzagSumMaxI32(res []int32) (sum uint64, maxU uint32) {
	if hasAVX2 && len(res) >= minAVXElements {
		return zigzagSumMaxAVX2(res)
	}
	return zigzagSumMaxGo(res)
}

//go:noescape
func zigzagSumMaxAVX2(res []int32) (sum uint64, maxU uint32)

// riceSums8I32 dispatches the eight Rice cost columns; inputs shorter than one
// vector use the pure-Go reference. RiceSums8 has checked that the totals fit the
// kernel's 32-bit lanes.
func riceSums8I32(sums *[8]uint64, res []int32, kLo uint) {
	if hasAVX2 && len(res) >= minAVXElements {
		riceSums8AVX2(sums, res, kLo)
		return
	}
	riceSums8Go(sums, res, kLo)
}

//go:noescape
func riceSums8AVX2(sums *[8]uint64, res []int32, kLo uint)

// fixedAbsSumsI32 dispatches the five fixed-predictor residual abs-sums.
func fixedAbsSumsI32(src []int32, sums *[5]uint64) {
	if hasAVX2 && len(src) >= fixedAbsMinLen {
		fixedAbsSumsSIMD(src, sums)
		return
	}
	fixedAbsSumsGo(src, sums)
}

func fixedAbsSumsKernel(src []int32, sums *[5]uint64) (orAbs uint32) {
	return fixedAbsSums32AVX2(src, sums)
}

//go:noescape
func fixedAbsSums32AVX2(src []int32, sums *[5]uint64) (orAbs uint32)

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
