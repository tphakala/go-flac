package rice

import (
	"math/bits"

	"github.com/tphakala/go-flac/internal/bitio"
	"github.com/tphakala/go-flac/internal/i32"
)

const (
	maxParam4  = 14 // method 0 (4-bit param), 15 is escape4
	maxParam5  = 30 // method 1 (5-bit param), 31 is escape5
	maxRawBits = 31 // escape width field is 5 bits (0..31)
	// maxPartitionOrder is the largest order the 4-bit partition-order field can
	// hold. feasiblePmax clamps to it so a caller passing a larger
	// Params.MaxPartitionOrder can never make WritePlanned write a truncated
	// order (e.g. 16 wrapping to 0) and corrupt the stream.
	maxPartitionOrder = 15
)

// zigzag maps a signed residual to the unsigned value the bitstream stores. It is
// the exact inverse of DecodeResidual's (u>>1)^-(u&1) de-interleave.
func zigzag(r int32) uint64 {
	return uint64(uint32((r << 1) ^ (r >> 31)))
}

// zigzag64 maps a signed int64 residual to the unsigned value the bitstream
// stores. Inverse of DecodeResidual's de-interleave. It accepts any int64; the
// frame encoder keeps the residuals it passes within RFC 9639's range
// (planSubframe64, residualsInRange).
func zigzag64(r int64) uint64 {
	return uint64((r << 1) ^ (r >> 63))
}

// PartPlan is the chosen coding for one partition. The fields stay unexported:
// the frame package holds []PartPlan opaquely (carrying a planned subframe's
// chosen partition coding from the planner to the writer) and passes it back to
// WritePlanned without reading the fields.
type PartPlan struct {
	escape  bool
	param   int // Rice parameter k (when !escape)
	rawBits int // raw sample width (when escape)
	payload int // bits for the partition body (excluding the parameter field itself)
}

// Scratch holds reusable Rice planning buffers owned by the caller (the encoder
// Workspace). Single-use within one planning call; safe to reuse across calls and
// across subframes. Buffers grow on demand to fit, then are reused.
type Scratch struct {
	sums  []uint64   // finest-order [partitions*stride] flattened, column c = parameter kLo+c
	sum0  []uint64   // finest-order per-partition zigzag sum
	maxU  []uint64   // finest-order per-partition max zigzag
	cur   []PartPlan // working per-order plan buffer
	plans []PartPlan // chosen (best) partition plan, returned aliased
}

// ensurePlan sizes the per-partition scratch (sum0, maxU, cur, plans), none of
// which depend on the number of parameter columns: the planner fills sum0 and
// maxU first and derives the columns from them.
func (s *Scratch) ensurePlan(parts int) {
	s.sum0 = resize(s.sum0, parts)
	s.maxU = resize(s.maxU, parts)
	s.cur = resize(s.cur, parts)
	s.plans = resize(s.plans, parts)
}

// resize returns buf with length n, reallocated only when it is too small. The
// contents are unspecified.
func resize[T any](buf []T, n int) []T {
	if cap(buf) < n {
		return make([]T, n)
	}
	return buf[:n]
}

// paramRange returns the Rice parameters [kLo, kHi] that choosePartition can
// evaluate for any partition of any order, derived from the finest-order sums in
// s.sum0. A partition with bit length est of its mean evaluates est-1 and est. The
// mean of a merged partition lies between those of its two halves, and so does its
// est, so the extremes of the finest order bound every coarser one. An empty first
// partition (predOrder equal to the partition length) has no mean and is skipped.
func (s *Scratch) paramRange(blockSize, predOrder, pmax int) (kLo, kHi int) {
	estLo, estHi := maxParam5+1, 0
	n := blockSize>>pmax - predOrder
	for _, sum := range s.sum0 {
		if n > 0 {
			est := lenQuo(sum, uint64(n))
			estLo, estHi = min(estLo, est), max(estHi, est)
		}
		n = blockSize >> pmax
	}
	kHi = min(estHi, maxParam5)
	return min(max(estLo-1, 0), kHi), kHi
}

// mergeUpward folds the current order's parts partitions into parts/2 coarser ones
// in place: adjacent columns and zigzag sums add, and the coarser maximum is the
// larger of the two finer ones.
func (s *Scratch) mergeUpward(parts, stride int) {
	for p := range parts / 2 {
		dst := s.sums[p*stride:][:stride]
		a := s.sums[2*p*stride:][:stride]
		b := s.sums[(2*p+1)*stride:][:stride]
		for c := range dst {
			dst[c] = a[c] + b[c]
		}
		s.sum0[p] = s.sum0[2*p] + s.sum0[2*p+1]
		s.maxU[p] = max(s.maxU[2*p], s.maxU[2*p+1])
	}
}

// feasiblePmax returns the largest feasible partition order for a block of the
// given size and predictor order, capped at maxPartOrder and never above
// maxPartitionOrder (the 4-bit field limit). It reproduces the pmax loop from
// the legacy planResidual: an order is feasible only when blockSize is divisible
// by 2^po and the resulting partition length is at least predOrder and nonzero
// (the contiguous prefix property). It depends only on these three ints, not on
// the residual values.
func feasiblePmax(blockSize, predOrder, maxPartOrder int) int {
	if maxPartOrder > maxPartitionOrder {
		maxPartOrder = maxPartitionOrder
	}
	pmax := 0
	for po := 1; po <= maxPartOrder; po++ {
		if blockSize%(1<<po) != 0 {
			break
		}
		partLen := blockSize >> po
		if partLen < predOrder || partLen == 0 {
			break
		}
		pmax = po
	}
	return pmax
}

// planPartition picks the cheapest coding for the zigzag values in zz.
func planPartition(zz []uint64) PartPlan {
	k, riceBitCount := bestParam(zz)

	// Escape alternative: store each residual raw at the max needed width. The width
	// field is 5 bits, so escape is only available when raw <= 31. If a residual needs
	// 32+ bits (possible at wide bit depth), escape cannot represent it and must be
	// skipped; the Rice parameter path or the subframe-level verbatim fallback covers it.
	var maxU uint64
	for _, u := range zz {
		if u > maxU {
			maxU = u
		}
	}
	if raw := bits.Len64(maxU); raw <= maxRawBits {
		escBits := 5 + raw*len(zz)
		if int64(escBits) < riceBitCount {
			return PartPlan{escape: true, rawBits: raw, payload: escBits}
		}
	}
	// Safe narrowing: riceBitCount <= ~131k for any real partition, inside int.
	return PartPlan{param: k, payload: int(riceBitCount)}
}

// bestParam returns the Rice parameter k minimizing payload bits for zz, and that
// bit count (unary quotients + remainders, not including the parameter field).
func bestParam(zz []uint64) (k int, bitCount int64) {
	var sum uint64
	for _, u := range zz {
		sum += u
	}
	n := len(zz)
	est := 0
	if n > 0 {
		mean := sum / uint64(n)
		est = bits.Len64(mean) // approximately floor(log2(mean))+1
	}
	// Search a window around the estimate to find the true minimum.
	lo, hi := est-1, est+2
	if lo < 0 {
		lo = 0
	}
	if hi > maxParam5 {
		hi = maxParam5
	}
	// When est > maxParam5+1, lo was set to est-1 > hi. Clamp lo down so the
	// loop always evaluates at least k=maxParam5 (the best feasible parameter).
	if lo > hi {
		lo = hi
	}
	best, bestBits := 0, int64(^uint64(0)>>1)
	for kk := lo; kk <= hi; kk++ {
		b := riceBits(zz, kk)
		if b < bestBits {
			bestBits, best = b, kk
		}
	}
	return best, bestBits
}

// riceBits counts the payload bits (unary + remainder) for zz with parameter k.
// The accumulator is int64 so a pathological partition (large residuals coded at a
// small k) cannot overflow on a 32-bit build, where a wrapped count would make
// bestParam choose a non-optimal parameter.
func riceBits(zz []uint64, k int) int64 {
	// k is a Rice parameter in [0, maxParam5]; the & 63 mask is a no-op on its
	// value but proves the shift count is < 64 to the compiler, which then drops
	// the oversized-shift guard (CMP/SBB/AND) from this per-residual hot loop.
	shift := uint(k) & 63
	// Each residual costs (u>>k) quotient bits + 1 stop bit + k remainder bits. The
	// constant per-residual term (1 + k) is summed once at the end rather than every
	// iteration, leaving just a shift-and-add in the hot loop.
	var quotients int64
	for _, u := range zz {
		quotients += int64(u >> shift)
	}
	return quotients + int64(len(zz))*(1+int64(k))
}

// EncodeResidual writes the partitioned Rice residual for res (the blockSize-
// predOrder residuals that follow the warmup samples) and returns the number of
// bits written (excluding any byte-alignment padding). It plans the partition
// then emits it via WritePlanned. The caller supplies sc; the chosen plan aliases
// sc.plans, so no other rice call may run between the PlanResidualInt32 below and
// the write loop.
func EncodeResidual(bw *bitio.Writer, res []int32, blockSize, predOrder, maxPartOrder int, sc *Scratch) int {
	_, plans, paramBits, _ := PlanResidualInt32(res, blockSize, predOrder, maxPartOrder, sc)
	return WritePlanned(bw, res, predOrder, blockSize, plans, paramBits)
}

// WritePlanned emits the partitioned-Rice body for res using a precomputed plan
// (from PlanResidualInt32 or PlanResidualInt64). It writes the 2-bit method, the
// 4-bit partition order, the per-partition parameter/escape fields, and the
// residual payloads, returning the bits written. It performs no search; the
// partition order is recovered from len(plans).
func WritePlanned[T Sample](bw *bitio.Writer, res []T, predOrder, blockSize int, plans []PartPlan, paramBits int) int {
	method := method4bit
	escapeCode := uint64(escape4)
	if paramBits == 5 {
		method = method5bit
		escapeCode = uint64(escape5)
	}
	po := bits.Len(uint(len(plans))) - 1 // len(plans) = 1<<po
	written := 2 + 4
	bw.WriteBits(uint64(method), 2)
	bw.WriteBits(uint64(po), 4)
	partLen := blockSize >> po
	idx := 0
	for p, pl := range plans {
		n := partLen
		if p == 0 {
			n = max(n-predOrder, 0)
		}
		written += paramBits + pl.payload
		if pl.escape {
			bw.WriteBits(escapeCode, uint(paramBits))
			bw.WriteBits(uint64(pl.rawBits), 5)
			for i := range n {
				bw.WriteSignedBits(int64(res[idx+i]), uint(pl.rawBits))
			}
		} else {
			bw.WriteBits(uint64(pl.param), uint(paramBits))
			bitio.WriteRice(bw, res[idx:idx+n], uint(pl.param))
		}
		idx += n
	}
	return written
}

// CostResidual returns the number of bits EncodeResidual would write for res,
// without actually writing to any buffer. It runs the identical planning path.
func CostResidual(res []int32, blockSize, predOrder, maxPartOrder int, sc *Scratch) int {
	_, _, _, total := PlanResidualInt32(res, blockSize, predOrder, maxPartOrder, sc)
	return total
}

// EncodeResidual64 is the int64-residual analogue of EncodeResidual, for wide
// (25-32 bps) subframes. It plans the partition then emits it via WritePlanned.
// The chosen plan aliases sc.plans, so no other rice call may run between the
// PlanResidualInt64 below and the write loop.
func EncodeResidual64(bw *bitio.Writer, res []int64, blockSize, predOrder, maxPartOrder int, sc *Scratch) int {
	_, plans, paramBits, _ := PlanResidualInt64(res, blockSize, predOrder, maxPartOrder, sc)
	return WritePlanned(bw, res, predOrder, blockSize, plans, paramBits)
}

// CostResidual64 returns the bits EncodeResidual64 would write for res.
func CostResidual64(res []int64, blockSize, predOrder, maxPartOrder int, sc *Scratch) int {
	_, _, _, total := PlanResidualInt64(res, blockSize, predOrder, maxPartOrder, sc)
	return total
}

// PlanResidualInt32 zigzags res internally and runs the libFLAC merge-upward
// search, writing the chosen plan into sc.plans. It returns the partition order,
// the plan (aliased into sc.plans, valid until the next call on the same Scratch),
// the param-field width, and the total payload bits. Per-partition sums are
// computed once at the finest feasible order and merged upward, instead of
// rescanning the residuals once per partition order; this is a decision-for-
// decision reformulation of the older per-order rescan search, which the output
// baseline in tools/quality pins for its signals.
func PlanResidualInt32(res []int32, blockSize, predOrder, maxPartOrder int, sc *Scratch) (bestPO int, plans []PartPlan, paramBits, totalBits int) {
	pmax := feasiblePmax(blockSize, predOrder, maxPartOrder)
	// Guard: po==0 itself must be feasible; otherwise fall back like the reference.
	if blockSize-predOrder < 0 || blockSize == 0 {
		zz := make([]uint64, len(res))
		for i, r := range res {
			zz[i] = zigzag(r)
		}
		return riceFallbackPlan(sc, zz)
	}

	P := 1 << pmax
	sc.ensurePlan(P)
	partLen := blockSize >> pmax
	n, rest := partLen-predOrder, res
	for p := range P {
		sum, maxU := i32.ZigzagSumMax(rest[:n])
		sc.sum0[p], sc.maxU[p] = sum, uint64(maxU)
		rest, n = rest[n:], partLen
	}

	// Only the parameters that can win are priced, in groups of eight columns, the
	// width of the kernel. RiceSums8 overwrites its row, so nothing is cleared.
	kLo, kHi := sc.paramRange(blockSize, predOrder, pmax)
	stride := (kHi - kLo + 8) &^ 7
	sc.sums = resize(sc.sums, P*stride)
	n, rest = partLen-predOrder, res
	for p := range P {
		row := sc.sums[p*stride:][:stride]
		for c := 0; c < stride; c += 8 {
			i32.RiceSums8((*[8]uint64)(row[c:]), rest[:n], uint(kLo+c), sc.sum0[p])
		}
		rest, n = rest[n:], partLen
	}
	return planFromTables(sc, blockSize, predOrder, pmax, kLo, kHi, stride)
}

// PlanResidualInt64 is the wide-path analogue of PlanResidualInt32 (zigzag64), in
// scalar code with exactly one column per parameter.
func PlanResidualInt64(res []int64, blockSize, predOrder, maxPartOrder int, sc *Scratch) (bestPO int, plans []PartPlan, paramBits, totalBits int) {
	pmax := feasiblePmax(blockSize, predOrder, maxPartOrder)
	if blockSize-predOrder < 0 || blockSize == 0 {
		zz := make([]uint64, len(res))
		for i, r := range res {
			zz[i] = zigzag64(r)
		}
		return riceFallbackPlan(sc, zz)
	}

	P := 1 << pmax
	sc.ensurePlan(P)
	partLen := blockSize >> pmax
	n, rest := partLen-predOrder, res
	for p := range P {
		var sum, maxU uint64
		for _, r := range rest[:n] {
			u := zigzag64(r)
			sum += u
			maxU = max(maxU, u)
		}
		sc.sum0[p], sc.maxU[p] = sum, maxU
		rest, n = rest[n:], partLen
	}

	kLo, kHi := sc.paramRange(blockSize, predOrder, pmax)
	stride := kHi - kLo + 1
	sc.sums = resize(sc.sums, P*stride)
	n, rest = partLen-predOrder, res
	for p := range P {
		row := sc.sums[p*stride:][:stride]
		clear(row) // accumulated with += below, and reused
		for _, r := range rest[:n] {
			// The & 63 masks are no-ops that let the compiler drop the
			// oversized-shift guard.
			u := zigzag64(r) >> (uint(kLo) & 63)
			for c := range row {
				row[c] += u >> (uint(c) & 63)
			}
		}
		rest, n = rest[n:], partLen
	}
	return planFromTables(sc, blockSize, predOrder, pmax, kLo, kHi, stride)
}

// planFromTables runs the order-selection over the finest-order tables already
// built into sc.sums, sc.sum0 and sc.maxU, where sc.sums holds the parameters from
// kLo on in rows of stride columns. It is type-independent: the only type-specific
// work (zigzag of the residuals) happened while the tables were built. It descends
// pmax..0, merging upward between orders, and copies the winning order's plans into
// sc.plans via a separate working buffer (sc.cur) so a later, smaller order
// cannot overwrite the chosen plans before they are returned.
func planFromTables(sc *Scratch, blockSize, predOrder, pmax, kLo, kHi, stride int) (bestPO int, plans []PartPlan, paramBits, totalBits int) {
	totalBits = int(^uint(0) >> 1)
	for po := pmax; po >= 0; po-- {
		parts := 1 << po
		cur := sc.cur[:parts]
		maxK := 0
		sumPayload := 0
		for p := range parts {
			n := blockSize >> po
			if p == 0 {
				n -= predOrder
			}
			cur[p] = choosePartition(sc.sums[p*stride:][:stride], sc.sum0[p], sc.maxU[p], n, kLo, kHi)
			if !cur[p].escape && cur[p].param > maxK {
				maxK = cur[p].param
			}
			sumPayload += cur[p].payload
		}
		pb := 4
		if maxK > maxParam4 {
			pb = 5
		}
		total := 2 + 4 + parts*pb + sumPayload
		if total <= totalBits { // <= so the smallest order wins on ties (we descend)
			totalBits, bestPO, paramBits = total, po, pb
			sc.plans = append(sc.plans[:0], cur...)
		}
		// Merge adjacent partition pairs into the next coarser table (in place).
		if po > 0 {
			sc.mergeUpward(parts, stride)
		}
	}
	return bestPO, sc.plans, paramBits, totalBits
}

// riceFallbackPlan reproduces planResidualReference's order-0 single-partition
// fallback for blocks where no partition order (not even order 0) is feasible.
func riceFallbackPlan(sc *Scratch, zz []uint64) (bestPO int, bestPlans []PartPlan, paramBits, totalBits int) {
	var pl PartPlan
	if len(zz) > 0 {
		pl = planPartition(zz)
	}
	paramBits = 4
	if !pl.escape && pl.param > maxParam4 {
		paramBits = 5
	}
	// Write the single-partition plan into the caller-owned scratch and return that
	// slice, so the result aliases sc.plans like the normal path (honoring the
	// PlanResidualInt* contract). This degenerate path is unreachable from the
	// encoder (predOrder is always < blockSize), so the cost is irrelevant; the
	// alias is purely for contract consistency.
	sc.plans = append(sc.plans[:0], pl)
	return 0, sc.plans, paramBits, 2 + 4 + paramBits + pl.payload
}

// choosePartition makes planPartition's choice for one partition from its
// precomputed tables: sums[k-kLo] for k in kLo..kHi, the zigzag sum sum0, the
// largest zigzag value maxU and the residual count n.
//
// With est the bit length of the mean, planPartition searches est-1 to est+2, but
// no k above est can win: the quotients sum(u>>est) add up to less than n, so each
// step up costs n bits and saves fewer. The clamps keep k within 0 and maxParam5,
// as in planPartition: est is 0 for a near-silent partition and can be 31 or more
// for a loud one. Only 64-bit zigzag sums that wrapped can put a merged est below
// kLo; the parameter is then poor but valid.
func choosePartition(sums []uint64, sum0, maxU uint64, n, kLo, kHi int) PartPlan {
	if n <= 0 {
		return PartPlan{}
	}
	est := lenQuo(sum0, uint64(n))
	lo := min(max(est-1, kLo), kHi)
	hi := min(max(est, kLo), kHi)
	best, bestBits := 0, int64(^uint64(0)>>1)
	for k := lo; k <= hi; k++ {
		b := int64(sums[k-kLo]) + int64(n)*(1+int64(k))
		if b < bestBits {
			bestBits, best = b, k
		}
	}
	// Escape alternative, byte-identical to planPartition.
	if raw := bits.Len64(maxU); raw <= maxRawBits {
		escBits := 5 + raw*n
		if int64(escBits) < bestBits {
			return PartPlan{escape: true, rawBits: raw, payload: escBits}
		}
	}
	return PartPlan{param: best, payload: int(bestBits)}
}

// lenQuo returns bits.Len64(s / n) without dividing. n must be at least 1. With
// d = Len64(s) - Len64(n), s/n lies strictly between 2^(d-1) and 2^(d+1), so the
// quotient has d or d+1 bits and one comparison decides. n<<d has the bit length
// of s, so it cannot overflow.
func lenQuo(s, n uint64) int {
	d := bits.Len64(s) - bits.Len64(n)
	if d < 0 {
		return 0
	}
	if s >= n<<uint(d) {
		return d + 1
	}
	return d
}
