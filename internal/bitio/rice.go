package bitio

import (
	"encoding/binary"
	"math/bits"
)

// ReadRice fills dst with Rice-coded, zigzag-folded signed values of parameter k
// (0..30): a unary quotient, then k remainder bits. It reads the same bits, feeds
// the tap the same bytes and returns the same errors as one ReadUnary and one
// ReadBits(k) per value.
//
// over reports whether any folded value was 2^32 or more, which leaves the signed
// 32-bit range. All of dst is still read, and such a value is truncated when T is 32
// bits wide. over is false when err is not nil.
func ReadRice[T ~int32 | ~int64](r *Reader, dst []T, k uint) (over bool, err error) {
	var high uint64
	for {
		n, h := readRiceBuffered(r, dst, k)
		high |= h
		dst = dst[n:]
		if len(dst) == 0 {
			return high != 0, nil
		}
		// The bulk loop ran short of buffered bytes, or met a symbol longer than the
		// accumulator can hold. The general calls read that one symbol, refill the block
		// when it runs out, and report any error.
		q, err := r.ReadUnary()
		if err != nil {
			return false, err
		}
		rem, err := r.ReadBits(k)
		if err != nil {
			return false, err
		}
		high |= highBits(q, k)
		dst[0] = unfold[T](q<<k | rem)
		dst = dst[1:]
	}
}

// readRiceBuffered decodes symbols into dst as long as 8 or more bytes of the block are
// left to load, and returns how many it decoded. It stops early at a symbol longer than a
// topped-up accumulator. high is nonzero when a folded value was 2^32 or more. It never
// reads from the source and never fails: it leaves the Reader in front of the first symbol
// it did not decode, so the general path meets the end of the stream at the same symbol,
// with the same bits left, as it would without this loop.
func readRiceBuffered[T ~int32 | ~int64](r *Reader, dst []T, k uint) (n int, high uint64) {
	// Without 8 bytes to load there is nothing to do here. A full accumulator has no room
	// for a refill, and its shift counts would reach 64. No call leaves one behind; if one
	// did, the general path would take the first symbol.
	if r.w-r.r < 8 || r.nbits > 63 {
		return 0, 0
	}
	buf, acc, nbits := r.buf[r.r:r.w], r.acc, r.nbits
	var loaded int
	if d, ok := any(dst).([]int32); ok {
		n, loaded, acc, nbits, high = readRice32(d, buf, k, acc, nbits)
	} else {
		n, loaded, acc, nbits, high = readRiceGo(dst, buf, k, acc, nbits)
	}
	r.r += loaded
	r.loaded += int64(loaded)
	r.nbits = nbits
	// ReadUnary, ReadBits and fill rely on zeros below the valid bits.
	r.acc = acc &^ (^uint64(0) >> (nbits & 63))
	if r.tap != nil {
		if fc := r.consumedBytes(); fc > r.tapCur {
			r.emitTaps(fc)
		}
	}
	return n, high >> 32
}

// readRiceGo decodes symbols of Rice parameter k (0..30) from buf into dst. It stops when
// dst is full, when fewer than 8 bytes of buf are left to load, or at a symbol longer than a
// topped-up accumulator, but never inside a symbol. It returns the number of symbols, the
// bytes of buf it loaded, and the accumulator in front of the next symbol. That can still
// hold whole symbols when the bytes ran out.
//
// acc holds nbits (0..63) valid bits, left-aligned, with zeros below them. accOut can hold
// a preview of the next byte below nbitsOut, which the caller has to mask off. high>>32 is
// nonzero exactly when a folded value was 2^32 or more; dst gets such a value truncated
// when T is 32 bits wide.
//
// readRice32, one per architecture, has the same contract for []int32, with a kernel where
// there is one. It reads the same values, but tops up at other places. The bytes it loaded and
// the bits it has left can therefore differ, and when the bytes run out it can stop at another
// symbol, earlier or later. A kernel loads only from buf and stores only to dst, and either may
// be empty. An element of dst from n on keeps its value or becomes 0, because ReadRice hands
// dst to its caller after an error too.
//
// The kernels decode a group of symbols for every top-up and check only once that the
// accumulator held them all: 4 symbols up to k = 10, which leaves 12 of the 56 bits to their
// quotients, and 3 up to k = 15, which leaves 8. In recordings of music and of birds at most
// 0.7% of the groups did not fit. Such a group is decoded again one symbol at a time, and so
// are the symbols of a larger k and the last few of dst, too few for a group. A folded value
// of a group cannot reach 2^32: its quotient is at most 63 and k at most 15.
//
// The accumulator is refilled with 8 bytes at once, but only the whole bytes that fit
// are counted in nbits. The bits below nbits are then a preview of the next byte.
// They are harmless here: a stop bit found among them makes need larger than nbits, so
// the symbol waits for the refill, which ORs the same bits into the same place.
func readRiceGo[T ~int32 | ~int64](dst []T, buf []byte, k uint, acc uint64, nbits uint) (n, pos int, accOut uint64, nbitsOut uint, high uint64) {
	// k and every shift count below are in range already. The masks, like pos >= 0 in
	// the loop condition, only let the compiler drop its range checks.
	k &= 31
	for n < len(dst) && pos >= 0 && pos+8 <= len(buf) {
		// Top up to 56..63 valid bits.
		acc |= binary.BigEndian.Uint64(buf[pos:]) >> (nbits & 63)
		pos += int((63 - nbits) >> 3)
		nbits |= 56
		before := n
		for n < len(dst) {
			z := uint(bits.LeadingZeros64(acc))
			need := z + 1 + k
			if need > nbits {
				break
			}
			// The top need bits, shifted down, are the stop bit and the remainder:
			// 1<<k | rem. Adding (z-1)<<k gives z<<k | rem (modulo 2^64, so z = 0 works
			// too). need is at most 63, so the sum stays below 2^36 and its high half is
			// an exact range test.
			u := acc>>((64-need)&63) + (uint64(z)-1)<<k
			high |= u
			dst[n] = unfold[T](u)
			n++
			acc <<= need & 63
			nbits -= need
		}
		if n == before {
			break // longer than a topped-up accumulator
		}
	}
	return n, pos, acc, nbits, high
}

// unfold maps a zigzag-folded value back to its signed value: 0, 1, 2, 3 become
// 0, -1, 1, -2.
func unfold[T ~int32 | ~int64](u uint64) T { return T(int64(u>>1) ^ -int64(u&1)) }

// highBits is nonzero exactly when the folded value (q<<k)|r is 2^32 or more, for
// any r below 2^k. It tests the quotient before the shift, so a q large enough to
// wrap q<<k in uint64 is still seen. k must be at most 30 (the largest 5-bit
// parameter below the escape code), so the shift count is at least 2.
func highBits(q uint64, k uint) uint64 { return q >> (32 - k) }
