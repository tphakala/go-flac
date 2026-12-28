//go:build linux && (amd64 || arm64)

package bitio

import (
	"math/rand/v2"
	"testing"

	"github.com/tphakala/go-flac/internal/memtest"
)

// TestReadRice32StaysInBounds decodes from and into slices that end at a page that faults,
// at every short length of both. k takes each loop of a kernel. The longest buf has more codes
// than the longest dst takes, so there a kernel has to reach the end of dst.
func TestReadRice32StaysInBounds(t *testing.T) {
	const maxBuf, maxDst = 256, 40
	guardedBuf, guardedDst := memtest.BeforeGuard[byte](t, maxBuf), memtest.BeforeGuard[int32](t, maxDst)
	for _, k := range []uint{3, 12, 20} {
		values := longPartition(rand.New(rand.NewPCG(uint64(k), 2)), 8*maxBuf, k)
		for i, v := range values {
			values[i] = min(v, 20<<k) // a kernel stops for good at a code too long for its accumulator
		}
		w := NewWriter()
		writeFolded(w, k, values)
		for bufLen := range maxBuf + 1 {
			buf := guardedBuf[maxBuf-bufLen:]
			copy(buf, w.Bytes())
			for dstLen := range maxDst + 1 {
				dst := guardedDst[maxDst-dstLen:]
				if fault := memtest.Faults(func() {
					if n, pos, _, nbits, _ := readRice32(dst, buf, k, 0, 0); n > dstLen || bufLen == maxBuf && n < dstLen || pos > bufLen || nbits > 63 {
						t.Errorf("k=%d buf=%d dst=%d: n=%d pos=%d nbits=%d", k, bufLen, dstLen, n, pos, nbits)
					}
				}); fault != nil {
					t.Fatalf("k=%d buf=%d dst=%d: %v", k, bufLen, dstLen, fault)
				}
			}
		}
	}
	if n, pos, _, _, _ := readRice32(guardedDst, nil, 3, 0, 0); n != 0 || pos != 0 {
		t.Errorf("nil buf: n=%d pos=%d, want 0 and 0", n, pos)
	}
}

// TestWriteRice32StaysInBounds writes from and into slices that end at a page that faults.
// The codes are the longest that a kernel still merges, by fours (14 bits) and by pairs (28
// bits), so its last store reaches as far as it can.
func TestWriteRice32StaysInBounds(t *testing.T) {
	if !hasRiceWriteKernel {
		t.Skip("no kernel for this CPU")
	}
	const maxRes, maxBuf = 64, 160
	guardedRes, guardedBuf := memtest.BeforeGuard[int32](t, maxRes), memtest.BeforeGuard[byte](t, maxBuf)
	for _, c := range []struct{ k, bits uint }{{3, 14}, {3, 28}, {20, 28}} {
		k := c.k
		for resLen := range maxRes + 1 {
			res := guardedRes[maxRes-resLen:]
			for i := range res {
				res[i] = unfold[int32](uint64(c.bits-1-k) << k)
			}
			for bufLen := range maxBuf + 1 {
				buf := guardedBuf[maxBuf-bufLen:]
				npend := uint(bufLen % 8)
				if fault := memtest.Faults(func() {
					if n, pos, _, left := writeRice32(res, buf, k, 0x55, npend); n%8 != 0 || n > resLen || pos > bufLen || left > 7 {
						t.Errorf("k=%d res=%d buf=%d: n=%d pos=%d npend=%d", k, resLen, bufLen, n, pos, left)
					}
				}); fault != nil {
					t.Fatalf("k=%d res=%d buf=%d: %v", k, resLen, bufLen, fault)
				}
			}
		}
	}
	if n, pos, _, _ := writeRice32(nil, nil, 3, 0, 0); n != 0 || pos != 0 {
		t.Errorf("nothing to write: n=%d pos=%d, want 0 and 0", n, pos)
	}
}
