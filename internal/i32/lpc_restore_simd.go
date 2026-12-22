//go:build amd64 || arm64

package i32

// SIMD side of LPCRestore, shared by amd64 and arm64. Each architecture supplies
// the CPU gate hasRestoreSIMD, the vector width restoreSIMDLanes and one kernel
// behind lpcRestoreKernel.
//
// The recurrence is serial across samples, so a kernel restores one sample per
// iteration and vectorizes only the sum over the taps. The newest
// restoreScalarTaps taps are multiplied one by one and the older ones in groups of
// restoreSIMDLanes. All sums are exact mod 2^64, so the grouping cannot change
// the result.

// restoreScalarTaps is the number of newest taps kept out of the vector loads. The
// samples they read were stored by the last few iterations with 4-byte stores, and
// a wide load that overlaps a store still in the store buffer cannot be forwarded
// from it, which costs about 15 cycles per sample.
const restoreScalarTaps = 4

// firstSIMDRestoreOrder backs FirstSIMDRestoreOrder: the SIMD kernel serves every
// order above the scalar ceiling.
func firstSIMDRestoreOrder() int {
	if !hasRestoreSIMD {
		return 0
	}
	return maxScalarRestoreOrder + 1
}

// lpcRestoreI32 runs the SIMD kernel where the CPU has it. Without it LPCRestore
// still wants the unrolled kernels for every order that has one, including those
// above the scalar ceiling, so the fallback is lpcRestoreScalar.
func lpcRestoreI32(out, residual, coeffs []int32, shift uint) {
	if hasRestoreSIMD && len(coeffs) <= maxLPCRestoreOrder {
		lpcRestoreSIMD(out, residual, coeffs, shift)
		return
	}
	lpcRestoreScalar(out, residual, coeffs, shift)
}

// lpcRestoreSIMD restores with the SIMD kernel, for orders 1..maxLPCRestoreOrder.
// The caller has checked hasRestoreSIMD and guarantees what LPCRestore does: equal
// lengths, order < len(out) and a shift of at most maxLPCShift.
func lpcRestoreSIMD(out, residual, coeffs []int32, shift uint) {
	order, n := len(coeffs), len(out)
	// The kernel always runs one group, so orders up to restoreScalarTaps have one
	// too, with zero coefficients.
	groups := (max(order-restoreScalarTaps, 1) + restoreSIMDLanes - 1) / restoreSIMDLanes
	// For each sample the kernel loads the head samples before it, more than order
	// when a group is padded. Starting at out[head] is all that keeps the first of
	// those loads inside the slice. The parity tests cannot see one that begins
	// early by padding alone, because those samples meet zero coefficients.
	head := min(n, restoreScalarTaps+restoreSIMDLanes*groups)
	lpcRestoreScalar(out[:head], residual[:head], coeffs, shift)
	if head == n {
		return
	}

	// Both arrays stay on the stack, and the zeros they start with pad the short
	// orders and the last group.
	var newest [restoreScalarTaps]int64
	var older [maxLPCRestoreOrder]int32
	for j, c := range coeffs {
		if j < restoreScalarTaps {
			newest[j] = int64(c)
			continue
		}
		// A vector load holds samples in ascending order, newest last, so the
		// coefficients are reversed within each group. The lane count is a power of
		// two, so the XOR does that.
		older[(j-restoreScalarTaps)^(restoreSIMDLanes-1)] = c
	}
	lpcRestoreKernel(&out[head], &residual[head], n-head, &newest, &older, groups, shift)
}
