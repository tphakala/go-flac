package bitio

import (
	"bytes"
	"fmt"
	"math"
	"math/rand"
	randv2 "math/rand/v2"
	"testing"
)

// bitOracle is a trivially correct MSB-first bit packer used as an independent
// reference for Writer. It records every written bit in order, then packs to
// bytes on demand. Its packing logic shares nothing with Writer's accumulator,
// so a parity match proves Writer produces the exact FLAC-stream bytes.
type bitOracle struct {
	bits []byte // one entry per bit (0 or 1), in MSB-first write order
}

func (o *bitOracle) writeBits(v uint64, n uint) {
	v &= (uint64(1) << n) - 1
	for i := int(n) - 1; i >= 0; i-- {
		o.bits = append(o.bits, byte((v>>uint(i))&1))
	}
}

func (o *bitOracle) writeSigned(v int64, n uint) {
	o.writeBits(uint64(v)&((uint64(1)<<n)-1), n)
}

func (o *bitOracle) writeUnary(q uint64) {
	for ; q > 0; q-- {
		o.bits = append(o.bits, 0)
	}
	o.bits = append(o.bits, 1)
}

func (o *bitOracle) align() {
	for len(o.bits)%8 != 0 {
		o.bits = append(o.bits, 0)
	}
}

// completeBytes packs only the whole-byte prefix of the written bits, mirroring
// Writer.Bytes() when a partial (<8 bit) tail is still pending.
func (o *bitOracle) completeBytes() []byte {
	nbytes := len(o.bits) / 8
	out := make([]byte, nbytes)
	for i := range out {
		var b byte
		for j := range 8 {
			b = (b << 1) | o.bits[i*8+j]
		}
		out[i] = b
	}
	return out
}

// TestWriterMatchesOracleByteAligned drives Writer and the oracle through the
// same randomized op stream and compares Bytes() at every byte-aligned point and
// after a final AlignByte. Widths stay within the documented 0..57 range.
func TestWriterMatchesOracleByteAligned(t *testing.T) {
	rng := rand.New(rand.NewSource(0xF1AC))
	for iter := range 200 {
		w := NewWriter()
		var o bitOracle
		nbits := 0
		ops := rng.Intn(400) + 50
		for k := range ops {
			switch rng.Intn(4) {
			case 0: // WriteBits, width 0..57
				n := uint(rng.Intn(58))
				v := rng.Uint64()
				w.WriteBits(v, n)
				o.writeBits(v, n)
				nbits += int(n)
			case 1: // WriteSignedBits, width 1..33
				n := uint(rng.Intn(33) + 1)
				v := int64(rng.Uint64()) >> (64 - n) // sign-extended n-bit value
				w.WriteSignedBits(v, n)
				o.writeSigned(v, n)
				nbits += int(n)
			case 2: // WriteUnary, quotient 0..200 (crosses 32/64 chunking)
				q := uint64(rng.Intn(201))
				w.WriteUnary(q)
				o.writeUnary(q)
				nbits += int(q) + 1
			case 3: // mid-stream Bytes() must match at any time for the whole-byte prefix
				if got, want := w.Bytes(), o.completeBytes(); !bytes.Equal(got, want) {
					t.Fatalf("iter %d op %d: mid-stream Bytes()=% x, want % x", iter, k, got, want)
				}
			}
		}
		w.AlignByte()
		o.align()
		if got, want := w.Bytes(), o.completeBytes(); !bytes.Equal(got, want) {
			t.Fatalf("iter %d (nbits=%d): aligned Bytes()=% x, want % x", iter, nbits, got, want)
		}
	}
}

// TestWriterBytesKeepsWritingAfterPartialFlush pins the continuation contract:
// calling Bytes() while a partial byte is pending must return the complete-byte
// prefix and leave the pending bits intact so later writes still land correctly.
func TestWriterBytesKeepsWritingAfterPartialFlush(t *testing.T) {
	w := NewWriter()
	w.WriteBits(0xABCDE, 20) // 2 whole bytes + 4 pending bits
	if got := w.Bytes(); !bytes.Equal(got, []byte{0xAB, 0xCD}) {
		t.Fatalf("after 20 bits, Bytes()=% x, want AB CD", got)
	}
	// Calling Bytes() again must be stable.
	if got := w.Bytes(); !bytes.Equal(got, []byte{0xAB, 0xCD}) {
		t.Fatalf("repeat Bytes()=% x, want AB CD", got)
	}
	w.WriteBits(0x7, 4) // completes the third byte: low nibble E then 7 -> 0xE7
	w.AlignByte()
	if got := w.Bytes(); !bytes.Equal(got, []byte{0xAB, 0xCD, 0xE7}) {
		t.Fatalf("final Bytes()=% x, want AB CD E7", got)
	}
}

// TestWriterWordBoundarySpanning forces writes that straddle the 64-bit
// accumulator boundary at every starting offset, then round-trips through Reader.
func TestWriterWordBoundarySpanning(t *testing.T) {
	for offset := uint(0); offset <= 57; offset++ {
		for width := uint(1); width <= 57; width++ {
			w := NewWriter()
			var o bitOracle
			if offset > 0 {
				w.WriteBits(0x1FFFFFFFFFFFFFF&0xA5A5A5A5A5A5A5, offset)
				o.writeBits(0x1FFFFFFFFFFFFFF&0xA5A5A5A5A5A5A5, offset)
			}
			v := uint64(0x123456789ABCDEF)
			w.WriteBits(v, width)
			o.writeBits(v, width)
			w.AlignByte()
			o.align()
			if got, want := w.Bytes(), o.completeBytes(); !bytes.Equal(got, want) {
				t.Fatalf("offset=%d width=%d: Bytes()=% x, want % x", offset, width, got, want)
			}
		}
	}
}

// TestWriterUnaryRoundTrip checks WriteUnary across the 32-bit chunk boundaries
// it uses internally, verified by reading the value back.
func TestWriterUnaryRoundTrip(t *testing.T) {
	for _, q := range []uint64{0, 1, 7, 31, 32, 33, 63, 64, 65, 95, 96, 127, 200, 1000} {
		w := NewWriter()
		w.WriteUnary(q)
		w.AlignByte()
		r := NewReader(bytes.NewReader(w.Bytes()))
		if got, err := r.ReadUnary(); err != nil || got != q {
			t.Fatalf("WriteUnary(%d) round-trip got %d err %v", q, got, err)
		}
	}
}

// TestWriteRiceMatchesOracle checks WriteRice at every parameter and register
// fill, with quotients around the longest code that still takes the fast path, and
// that writing can continue from the state it leaves.
func TestWriteRiceMatchesOracle(t *testing.T) {
	for k := range uint(31) {
		var res []int64
		for _, q := range []uint64{0, 1, uint64(62 - k), uint64(63 - k), uint64(64 - k), uint64(65 - k), 200} {
			lo := q << k
			hi := lo | (1<<k - 1)
			for _, u := range []uint64{lo, hi} {
				res = append(res, int64(u>>1)^-int64(u&1))
			}
		}
		if k >= 16 { // the quotient of an extreme is too long to write at a small k
			res = append(res, math.MinInt32, math.MaxInt32)
		}
		var narrow []int32
		for _, r := range res {
			if int64(int32(r)) == r {
				narrow = append(narrow, int32(r))
			}
		}
		for fill := range uint(64) {
			// One residual per call, so each of them starts at this fill.
			for i := range res {
				checkWriteRice(t, res[i:i+1], k, fill)
			}
			for i := range narrow {
				checkWriteRice(t, narrow[i:i+1], k, fill)
			}
			checkWriteRice(t, res, k, fill)
			checkWriteRice(t, narrow, k, fill)
		}
	}
}

func checkWriteRice[T ~int32 | ~int64](t *testing.T, res []T, k, fill uint) {
	t.Helper()
	w := NewWriter()
	var o bitOracle
	for range fill {
		w.WriteBits(1, 1)
		o.writeBits(1, 1)
	}
	WriteRice(w, res, k)
	for _, r := range res {
		u := uint64(int64(r)) << 1
		if r < 0 {
			u = ^u
		}
		o.writeUnary(u >> k)
		o.writeBits(u, k)
	}
	// Zeros show a register left dirty below its fill, which ones would hide.
	w.WriteBits(1, 57)
	o.writeBits(1, 57)
	w.AlignByte()
	o.align()
	if !bytes.Equal(w.Bytes(), o.completeBytes()) {
		t.Fatalf("k=%d fill=%d res=%d: output differs from the oracle", k, fill, res)
	}
}

// TestWriteRiceLongPartitions runs checkWriteRiceKernel over partitions of many blocks. The
// overlong codes of longPartition, the lengths and the room move every place where the
// kernel stops and the portable loop goes on.
func TestWriteRiceLongPartitions(t *testing.T) {
	for k := range uint(31) {
		t.Run(fmt.Sprintf("k %d", k), func(t *testing.T) {
			t.Parallel()
			rng := randv2.New(randv2.NewPCG(uint64(k), 1))
			for fill := range uint(64) {
				for range 12 {
					res := make([]int32, rng.IntN(200))
					for i, u := range longPartition(rng, len(res), k) {
						res[i] = unfold[int32](u & math.MaxUint32)
					}
					checkWriteRiceKernel(t, res, k, fill, rng.IntN(600))
				}
			}
		})
	}
}

// checkWriteRiceKernel compares WriteRice, which a kernel may take, with the portable loop,
// which TestWriteRiceMatchesOracle checks. Both start with fill bits in the register, and
// the first with room bytes of spare capacity.
func checkWriteRiceKernel(t *testing.T, res []int32, k, fill uint, room int) {
	t.Helper()
	if !hasRiceWriteKernel {
		t.Skip("no kernel for this CPU")
	}
	got, want := &Writer{buf: make([]byte, 0, room)}, NewWriter()
	for range fill {
		got.WriteBits(1, 1)
		want.WriteBits(1, 1)
	}
	WriteRice(got, res, k)
	writeRiceGo(want, res, k)
	for _, w := range []*Writer{got, want} {
		w.WriteBits(1, 57) // zeros show a register left dirty below its fill
		w.AlignByte()
	}
	if !bytes.Equal(got.Bytes(), want.Bytes()) {
		t.Fatalf("k=%d fill=%d room=%d res=%d:\n got % x\nwant % x", k, fill, room, res, got.Bytes(), want.Bytes())
	}
}

// TestWriteRiceKeepsReservedCapacity checks that WriteRice does not reallocate a buffer that
// has room for its codes to the last byte, which is what a caller of Grow relies on.
func TestWriteRiceKeepsReservedCapacity(t *testing.T) {
	const k = 5
	res := benchResiduals(1000, k)
	ref := NewWriter()
	WriteRice(ref, res, k)
	ref.AlignByte()
	size := len(ref.Bytes())

	w := &Writer{buf: make([]byte, 0, size)}
	WriteRice(w, res, k)
	w.AlignByte()
	if got := cap(w.buf); got != size {
		t.Errorf("capacity went from %d to %d bytes", size, got)
	}
}

// TestWriteRice32StopsAtLongCodes checks where the kernel stops against the rule stated at
// writeRiceBlocks, for quotients up to the largest there is. WriteRice cannot show those: at
// a small parameter one such code takes half a gigabyte.
func TestWriteRice32StopsAtLongCodes(t *testing.T) {
	if !hasRiceWriteKernel {
		t.Skip("no kernel for this CPU")
	}
	buf := make([]byte, 1024)
	for k := range uint(maxRiceKernelParam + 1) {
		rng := randv2.New(randv2.NewPCG(uint64(k), 4))
		fits := (56 - 2*(k+1)) << k // the largest value that fits next to a quotient of 0
		for range 2000 {
			res := make([]int32, 32)
			var pairs [16]uint64 // the length of each two neighbouring codes
			for i := range res {
				u := uint64(rng.Uint32N(2 << k))
				if rng.Uint32N(12) == 0 {
					u = []uint64{uint64(fits), uint64(fits + 1<<k), 1 << 31, math.MaxUint32 - 1, math.MaxUint32}[rng.IntN(5)]
				}
				res[i] = unfold[int32](u)
				pairs[i/2] += u>>k + 1 + uint64(k)
			}
			want, wantBits := 0, uint64(5)
			for want < len(res) && max(pairs[want/2], pairs[want/2+1], pairs[want/2+2], pairs[want/2+3]) <= 56 {
				for _, bits := range pairs[want/2 : want/2+4] {
					wantBits += bits
				}
				want += 8
			}
			n, pos, _, npend := writeRice32(res, buf, k, 0x15, 5)
			if gotBits := uint64(8*pos) + uint64(npend); n != want || gotBits != wantBits {
				t.Fatalf("k=%d pairs=%d: took %d residuals in %d bits, want %d in %d", k, pairs, n, gotBits, want, wantBits)
			}
		}
	}
}
