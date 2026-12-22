package i32

import (
	"encoding/binary"
	"slices"
	"testing"
)

// Differential fuzz targets for the i32 codec primitives. Every i32 kernel is
// bit-exact against its pure-Go reference by construction (integer arithmetic
// has no accumulation-order or rounding freedom), so each target asserts exact
// equality. The high-value bug class is tail/remainder handling at arbitrary
// lengths around the 8/16-lane unrolls and the SIMD dispatch thresholds; the
// seeds bracket those boundaries and the fuzzer widens the length space. Seeds
// run under plain `go test`; `go test -fuzz=FuzzXxx` explores further.

// i32sFromBits reinterprets raw bytes as little-endian int32s, one per 4-byte
// chunk. This organically reaches the full int32 range including MinInt32/
// MaxInt32, which is where the zigzag fold and the order-4 difference overflow.
func i32sFromBits(raw []byte) []int32 {
	out := make([]int32, len(raw)/4)
	for i := range out {
		out[i] = int32(binary.LittleEndian.Uint32(raw[i*4:]))
	}
	return out
}

// lenSeeds returns raw byte buffers whose int32 element counts (bytes ÷ 4)
// cover 0 through ~70, hitting every remainder around the 8/16-lane unrolls,
// plus a couple of larger blocks.
func lenSeeds() [][]byte {
	lens := []int{0, 1, 2, 3, 4, 7, 8, 9, 15, 16, 17, 23, 24, 31, 32, 33, 47, 48, 63, 64, 65, 70, 128, 257}
	seeds := make([][]byte, len(lens))
	for i, n := range lens {
		raw := make([]byte, n*4)
		for j := range raw {
			raw[j] = byte(j*37 + 11)
		}
		seeds[i] = raw
	}
	return seeds
}

func addLenSeeds(f *testing.F) {
	f.Helper()
	for _, raw := range lenSeeds() {
		f.Add(raw)
	}
}

// addShiftSeeds is addLenSeeds for the targets that shift their samples right.
// Raw int32 values almost always exceed what the 32-bit-lane kernels take and
// would only fuzz the pure-Go fallback; the seeds put samples on both sides.
func addShiftSeeds(f *testing.F) {
	f.Helper()
	for _, raw := range lenSeeds() {
		for _, shift := range []uint8{0, 6, 7, 16} {
			f.Add(raw, shift)
		}
	}
}

// shiftedI32s is i32sFromBits with every sample shifted right by shift mod 32.
func shiftedI32s(raw []byte, shift uint8) []int32 {
	out := i32sFromBits(raw)
	for i := range out {
		out[i] >>= shift & 31
	}
	return out
}

func equalI32(t *testing.T, op string, got, want []int32) {
	t.Helper()
	if len(got) != len(want) {
		t.Fatalf("%s: length got %d want %d", op, len(got), len(want))
	}
	for i := range got {
		if got[i] != want[i] {
			t.Fatalf("%s: index %d got %d want %d (len=%d)", op, i, got[i], want[i], len(got))
		}
	}
}

func FuzzI32Add(f *testing.F) {
	addLenSeeds(f)
	f.Fuzz(func(t *testing.T, raw []byte) {
		v := i32sFromBits(raw)
		h := len(v) / 2
		a, b := v[:h], v[h:2*h]
		got := make([]int32, h)
		want := make([]int32, h)
		Add(got, a, b)
		addGo(want, a, b)
		equalI32(t, "Add", got, want)

		Sub(got, a, b)
		subGo(want, a, b)
		equalI32(t, "Sub", got, want)
	})
}

func FuzzI32MidSide(f *testing.F) {
	addLenSeeds(f)
	f.Fuzz(func(t *testing.T, raw []byte) {
		v := i32sFromBits(raw)
		h := len(v) / 2
		left, right := v[:h], v[h:2*h]
		mid := make([]int32, h)
		side := make([]int32, h)
		midRef := make([]int32, h)
		sideRef := make([]int32, h)
		MidSideEncode(mid, side, left, right)
		midSideEncodeGo(midRef, sideRef, left, right)
		equalI32(t, "MidSideEncode.mid", mid, midRef)
		equalI32(t, "MidSideEncode.side", side, sideRef)

		// Round-trip: decode the SIMD-encoded mid/side and compare to the
		// reference decode of the same channels.
		l2 := make([]int32, h)
		r2 := make([]int32, h)
		lRef := make([]int32, h)
		rRef := make([]int32, h)
		MidSideDecode(l2, r2, mid, side)
		midSideDecodeGo(lRef, rRef, midRef, sideRef)
		equalI32(t, "MidSideDecode.left", l2, lRef)
		equalI32(t, "MidSideDecode.right", r2, rRef)
	})
}

func FuzzI32Diff(f *testing.F) {
	addLenSeeds(f)
	type diffPair struct {
		name string
		simd func(dst, src []int32)
		ref  func(dst, src []int32)
	}
	pairs := []diffPair{
		{diffNames[1], Diff1, diff1Go}, {diffNames[2], Diff2, diff2Go},
		{diffNames[3], Diff3, diff3Go}, {diffNames[4], Diff4, diff4Go},
	}
	restorePairs := []diffPair{
		{restoreNames[1], Restore1, restore1Go}, {restoreNames[2], Restore2, restore2Go},
		{restoreNames[3], Restore3, restore3Go}, {restoreNames[4], Restore4, restore4Go},
	}
	f.Fuzz(func(t *testing.T, raw []byte) {
		src := i32sFromBits(raw)
		got := make([]int32, len(src))
		want := make([]int32, len(src))
		for _, p := range pairs {
			p.simd(got, src)
			p.ref(want, src)
			equalI32(t, p.name, got, want)
		}
		for _, p := range restorePairs {
			p.simd(got, src)
			p.ref(want, src)
			equalI32(t, p.name, got, want)
		}
	})
}

func FuzzI32LPC(f *testing.F) {
	addLenSeeds(f)
	f.Fuzz(func(t *testing.T, raw []byte) {
		v := i32sFromBits(raw)
		n := len(v)
		if n < 3 {
			return
		}
		// order in [1, min(maxLPCRestoreOrder, n-1)] so the public guard
		// (order == 0 || order >= n) is not triggered and the kernel runs.
		maxOrder := min(n-1, maxLPCRestoreOrder)
		order := 1 + int(raw[0])%maxOrder
		shift := uint(raw[len(raw)-1]) % (maxLPCShift + 1)
		// Use the leading `order` samples as coefficients (full int32 range);
		// both the SIMD and Go paths accumulate in int64 with identical wrapping.
		coeffs := slices.Clone(v[:order])
		samples := v

		res := make([]int32, n)
		resRef := make([]int32, n)
		LPCResidualEncode(res, samples, coeffs, shift)
		lpcResidualEncodeGo(resRef, samples, coeffs, shift)
		equalI32(t, "LPCResidualEncode", res, resRef)

		out := make([]int32, n)
		outRef := make([]int32, n)
		LPCRestore(out, res, coeffs, shift)
		lpcRestoreGo(outRef, resRef, coeffs, shift)
		equalI32(t, "LPCRestore", out, outRef)

		// Called directly, the dispatcher runs the SIMD kernel, where there is
		// one, at the orders LPCRestore keeps on the scalar kernels too.
		clear(out)
		lpcRestoreI32(out, res, coeffs, shift)
		equalI32(t, "lpcRestoreI32", out, outRef)

		lpcRestoreI32(res, res, coeffs, shift)
		equalI32(t, "lpcRestoreI32 in place", res, outRef)
	})
}

// FuzzI32LPCNarrow drives the int32-accumulating restore with data that satisfies
// its precondition: samples sign-extended to bps bits and coefficients whose
// absolute sum is at most 2^(32-bps) - 2, which makes LPCRestoreNarrowSafe true
// for every shift. The restore must then reproduce the samples exactly and match
// the int64 reference. (FuzzI32LPC keeps testing the int64 path with full-range
// data, which almost never satisfies the predicate.)
func FuzzI32LPCNarrow(f *testing.F) {
	addLenSeeds(f)
	// Predicate-edge seeds: extreme samples with large same-sign coefficients.
	f.Add([]byte{0x00, 0x00, 0x00, 0x80, 0x00, 0x00, 0x00, 0x80, 0xff, 0xff, 0xff, 0x7f, 0x01, 0x00, 0x00, 0x80, 0x07, 0x1f})
	f.Add([]byte{0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0x00, 0x00})
	f.Fuzz(func(t *testing.T, raw []byte) {
		v := i32sFromBits(raw)
		n := len(v)
		if n < 3 {
			return
		}
		maxOrder := min(n-1, maxLPCRestoreOrder)
		order := 1 + int(raw[0])%maxOrder
		bps := 1 + uint(raw[len(raw)-2])%25
		shift := uint(raw[len(raw)-1]) % (maxLPCShiftNarrow + 1)

		samples := make([]int32, n)
		for i, x := range v {
			samples[i] = x << (32 - bps) >> (32 - bps) // sign-extend to bps bits
		}
		budget := uint64(1)<<(32-bps) - 2
		coeffs := make([]int32, order)
		for j := range coeffs {
			m := int64(uint64(uint32(v[j])>>1) % (budget/uint64(order) + 1))
			if v[j]&1 != 0 {
				m = -m
			}
			coeffs[j] = int32(m)
		}
		if !LPCRestoreNarrowSafe(coeffs, bps, shift) {
			t.Fatalf("generated coefficients rejected: bps=%d shift=%d coeffs=%v", bps, shift, coeffs)
		}

		res := make([]int32, n)
		lpcResidualEncodeGo(res, samples, coeffs, shift)

		ref := make([]int32, n)
		lpcRestoreGo(ref, res, coeffs, shift)
		equalI32(t, "lpcRestoreGo", ref, samples)

		out := make([]int32, n)
		LPCRestoreNarrow(out, res, coeffs, shift)
		equalI32(t, "LPCRestoreNarrow", out, samples)

		if order <= maxScalarKernelOrderNarrow {
			clear(out) // the kernel must produce every sample itself
			lpcRestoreScalarNarrow(out, res, coeffs, shift)
			equalI32(t, "lpcRestoreScalarNarrow", out, samples)
		}

		clear(out)
		lpcRestoreGoNarrow(out, res, coeffs, shift)
		equalI32(t, "lpcRestoreGoNarrow", out, samples)

		inPlace := slices.Clone(res)
		LPCRestoreNarrow(inPlace, inPlace, coeffs, shift)
		equalI32(t, "LPCRestoreNarrow in place", inPlace, samples)

		// Unconstrained residuals: the warm-up stays within bps (as a decoded
		// subframe's does) but the rest is raw, so restored samples may leave bps.
		// The two kernels must still agree up to and including the first sample
		// outside bps, because their histories are in range until then and the
		// int32 sum is exact for an in-range history. The frame decoder
		// (decodeSubframeT in internal/frame) rejects any subframe with such a
		// sample, so it never returns the later, route-dependent values.
		wild := slices.Clone(v)
		copy(wild, samples[:order])
		wide := make([]int32, n)
		LPCRestore(wide, wild, coeffs, shift)
		narrow := make([]int32, n)
		LPCRestoreNarrow(narrow, wild, coeffs, shift)
		through := n
		for i := order; i < n; i++ {
			if wide[i]<<(32-bps)>>(32-bps) != wide[i] {
				through = i + 1
				break
			}
		}
		equalI32(t, "LPCRestoreNarrow vs LPCRestore up to the first out-of-range sample", narrow[:through], wide[:through])
	})
}

func FuzzI32Rice(f *testing.F) {
	addShiftSeeds(f)
	f.Fuzz(func(t *testing.T, raw []byte, shift uint8) {
		res := shiftedI32s(raw, shift)
		sum, maxU := ZigzagSumMax(res)
		if wantSum, wantMax := zigzagSumMaxGo(res); sum != wantSum || maxU != wantMax {
			t.Fatalf("ZigzagSumMax got (%d,%d) want (%d,%d) (len=%d)", sum, maxU, wantSum, wantMax, len(res))
		}
		for kLo := range uint(maxRiceParam + 1) {
			var got, want [8]uint64
			RiceSums8(&got, res, kLo, sum)
			riceSums8Go(&want, res, kLo)
			if got != want {
				t.Fatalf("RiceSums8 kLo=%d got %v want %v (len=%d)", kLo, got, want, len(res))
			}
		}
	})
}

func FuzzI32FixedAbsSums(f *testing.F) {
	addShiftSeeds(f)
	f.Fuzz(func(t *testing.T, raw []byte, shift uint8) {
		src := shiftedI32s(raw, shift)
		var got, want [5]uint64
		FixedAbsSums(src, &got)
		fixedAbsSumsGo(src, &want)
		if got != want {
			t.Fatalf("FixedAbsSums got %v want %v (len=%d)", got, want, len(src))
		}
	})
}

func FuzzI32MinMax(f *testing.F) {
	addLenSeeds(f)
	f.Fuzz(func(t *testing.T, raw []byte) {
		res := i32sFromBits(raw)
		if len(res) == 0 {
			return
		}
		gotMin, gotMax := MinMax(res)
		wantMin, wantMax := minMaxGo(res)
		if gotMin != wantMin || gotMax != wantMax {
			t.Fatalf("MinMax got (%d,%d) want (%d,%d) (len=%d)", gotMin, gotMax, wantMin, wantMax, len(res))
		}
	})
}

func FuzzI32Interleave(f *testing.F) {
	addLenSeeds(f)
	f.Fuzz(func(t *testing.T, raw []byte) {
		v := i32sFromBits(raw)
		h := len(v) / 2
		a, b := v[:h], v[h:2*h]
		dst := make([]int32, 2*h)
		dstRef := make([]int32, 2*h)
		Interleave2(dst, a, b)
		interleave2Go(dstRef, a, b)
		equalI32(t, "Interleave2", dst, dstRef)

		da := make([]int32, h)
		db := make([]int32, h)
		daRef := make([]int32, h)
		dbRef := make([]int32, h)
		Deinterleave2(da, db, dst)
		deinterleave2Go(daRef, dbRef, dstRef)
		equalI32(t, "Deinterleave2.a", da, daRef)
		equalI32(t, "Deinterleave2.b", db, dbRef)
	})
}
