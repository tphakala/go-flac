package rice

import (
	"math/rand"
	"slices"
	"testing"
)

// refPlan is the per-order rescan search the planner has to reproduce: it prices
// every partition of every order from its zigzag values with planPartition.
func refPlan(zz []uint64, blockSize, predOrder, maxPO int) (bestPO int, plans []PartPlan, paramBits, totalBits int) {
	totalBits = int(^uint(0) >> 1)
	for po := feasiblePmax(blockSize, predOrder, maxPO); po >= 0; po-- {
		total, maxK, rest := 0, 0, zz
		cur := make([]PartPlan, 1<<po)
		for p := range cur {
			n := blockSize >> po
			if p == 0 {
				n -= predOrder
			}
			cur[p] = planPartition(rest[:n])
			rest = rest[n:]
			if !cur[p].escape {
				maxK = max(maxK, cur[p].param)
			}
			total += cur[p].payload
		}
		pb := 4
		if maxK > maxParam4 {
			pb = 5
		}
		total += 2 + 4 + pb<<po
		if total <= totalBits {
			bestPO, plans, paramBits, totalBits = po, cur, pb, total
		}
	}
	return bestPO, plans, paramBits, totalBits
}

// randSegments returns residuals whose loudness changes at random places, from
// silence to the full int32 range, so the partitions of a block need parameters
// far apart. Some blocks are quiet with rare spikes, which favors escape codes.
func randSegments(rng *rand.Rand, n int) []int32 {
	res := make([]int32, n)
	spiky := rng.Intn(4) == 0
	left, width := 0, 0
	for i := range res {
		if left == 0 {
			left = 1 + rng.Intn(max(1, n>>rng.Intn(5)))
			width = rng.Intn(33)
		}
		left--
		if spiky && i%50 != 0 {
			res[i] = int32(rng.Intn(3) - 1)
		} else {
			res[i] = int32(int64(int32(rng.Uint32())) >> (32 - width))
		}
	}
	return res
}

func TestPlanMatchesPerOrderRescan(t *testing.T) {
	rng := rand.New(rand.NewSource(1))
	var sc Scratch // shared, so state left over from another block would show
	for it := range 8000 {
		predOrder := rng.Intn(13)
		var blockSize int
		switch rng.Intn(4) {
		case 0:
			blockSize = max(1, predOrder<<rng.Intn(5)) // the first partition can be empty
		case 1:
			blockSize = predOrder + 1 + rng.Intn(600)
		case 2:
			blockSize = 16 << rng.Intn(6)
		case 3:
			blockSize = 192
		}
		maxPO := rng.Intn(9)
		res := randSegments(rng, blockSize-predOrder)
		zz := make([]uint64, len(res))
		res64 := make([]int64, len(res))
		for i, r := range res {
			zz[i], res64[i] = zigzag(r), int64(r)
		}
		wantPO, wantPlans, wantPB, wantTotal := refPlan(zz, blockSize, predOrder, maxPO)
		check := func(name string, po int, plans []PartPlan, pb, total int) {
			t.Helper()
			if po != wantPO || pb != wantPB || total != wantTotal || !slices.Equal(plans, wantPlans) {
				t.Fatalf("block %d (%s, size %d, order %d, max partition order %d):\n got order %d, %d-bit parameters, %d bits, %v\nwant order %d, %d-bit parameters, %d bits, %v",
					it, name, blockSize, predOrder, maxPO, po, pb, total, plans, wantPO, wantPB, wantTotal, wantPlans)
			}
		}
		po, plans, pb, total := PlanResidualInt32(res, blockSize, predOrder, maxPO, &sc)
		check("int32", po, plans, pb, total)
		po, plans, pb, total = PlanResidualInt64(res64, blockSize, predOrder, maxPO, &sc)
		check("int64", po, plans, pb, total)
	}
}

// TestPlanResidualInt64WrappedSum checks that residuals whose zigzag sum wraps 64
// bits still give a plan that can be written. Both residuals need the largest
// parameter, but the merged sum wraps to 0, whose estimate lies below the table's
// first column. The frame encoder checks the residual range before planning, but
// CostResidual64 on its own does not.
func TestPlanResidualInt64WrappedSum(t *testing.T) {
	var sc Scratch
	_, plans, paramBits, _ := PlanResidualInt64([]int64{1 << 62, 1 << 62}, 2, 0, 1, &sc)
	if paramBits != 5 || len(plans) == 0 {
		t.Fatalf("got %d partitions with %d-bit parameters, want 5-bit parameters", len(plans), paramBits)
	}
	for i, pl := range plans {
		if pl.escape || pl.param != maxParam5 {
			t.Errorf("partition %d: escape %v, parameter %d, want parameter %d", i, pl.escape, pl.param, maxParam5)
		}
	}
}
