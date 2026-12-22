package i32

// Rice zigzag cost search for the FLAC codec.
//
// FLAC Rice-codes each residual by mapping it to an unsigned symbol with the
// zigzag fold zigzag(r) = (r<<1) ^ (r>>31) (0,-1,1,-2,2 -> 0,1,2,3,4) and then
// writing that symbol in a Rice code with parameter k: the high bits u>>k in
// unary (u>>k zero bits plus a stop bit) followed by the low k bits verbatim.
// One symbol therefore costs (u>>k) + 1 + k bits, so a block of n residuals
// costs
//
//	bits(k) = Σ_i (zigzag(res[i]) >> k) + n*(k+1)
//
// The planner in internal/rice makes two passes over a partition. ZigzagSumMax
// gives the mean, which bounds the parameters worth pricing, and the maximum,
// which prices the escape code. RiceSums8 then computes the sums for only those
// parameters.

// ZigzagSumMax returns the sum and the largest of the zigzag values of res,
// (0, 0) if res is empty. The sum cannot overflow for any realistic block length.
func ZigzagSumMax(res []int32) (sum uint64, maxU uint32) {
	return zigzagSumMaxI32(res)
}

// RiceSums8 fills sums with the unary-bit totals of eight adjacent parameters:
//
//	sums[j] = Σ_i (zigzag(res[i]) >> (kLo+j))   for j in [0, 8)
//
// sums is fully overwritten. kLo is at most 30. total is the zigzag sum of res,
// or an upper bound on it: the SIMD kernels add in 32-bit lanes, and no column
// can exceed total>>kLo, so they run only when that is below 2^32.
func RiceSums8(sums *[8]uint64, res []int32, kLo uint, total uint64) {
	if total>>kLo < 1<<32 {
		riceSums8I32(sums, res, kLo)
		return
	}
	riceSums8Go(sums, res, kLo)
}
