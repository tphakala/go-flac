package bitio

import (
	"bytes"
	"errors"
	"fmt"
	"io"
	"math/rand/v2"
	"slices"
	"testing"
	"testing/iotest"
)

// ricePart is one partition of a ReadRice sequence: n symbols of parameter k.
type ricePart struct {
	k uint
	n int
}

// Tap modes of a riceCase.
const (
	tapNone = iota
	tapPerByte
	tapDeferred
	numTapModes
)

// Source kinds of a riceCase.
const (
	srcPlain   = iota // io.EOF on the call after the last byte
	srcDataEOF        // io.EOF together with the last bytes
	srcDataErr        // errBoom together with the last bytes
	numSources
)

// riceCase is one stream and the way ReadRice is run over it.
type riceCase struct {
	data    []byte
	parts   []ricePart
	skip    uint // bits read before the first partition
	block   int  // Reader block size
	tap     int
	source  int
	prefill bool // fill the empty accumulator first, which leaves nbits at 64
}

func (c *riceCase) String() string {
	return fmt.Sprintf("len=%d skip=%d block=%d tap=%d source=%d parts=%v", len(c.data), c.skip, c.block, c.tap, c.source, c.parts)
}

func (c *riceCase) reader() *Reader {
	var src io.Reader = bytes.NewReader(c.data)
	switch c.source {
	case srcDataEOF:
		src = iotest.DataErrReader(src)
	case srcDataErr:
		src = iotest.DataErrReader(io.MultiReader(src, iotest.ErrReader(errBoom)))
	}
	return NewReaderSize(src, c.block)
}

// readRiceReference is the symbol-at-a-time decode ReadRice has to match.
func readRiceReference[T ~int32 | ~int64](r *Reader, dst []T, k uint) (over bool, err error) {
	for i := range dst {
		q, err := r.ReadUnary()
		if err != nil {
			return false, err
		}
		rem, err := r.ReadBits(k)
		if err != nil {
			return false, err
		}
		over = over || q >= 1<<(32-k)
		u := q<<k | rem
		v := int64(u >> 1)
		if u&1 != 0 {
			v = -v - 1
		}
		dst[i] = T(v)
	}
	return over, nil
}

// checkReaderState checks what the other Reader methods rely on between calls: at
// most 63 valid bits, zeros below them, and every valid bit still present in
// buf[:r.r].
func checkReaderState(t *testing.T, c *riceCase, r *Reader) {
	t.Helper()
	if r.nbits > 63 {
		t.Fatalf("%v: nbits = %d, want at most 63", c, r.nbits)
	}
	if low := r.acc << r.nbits; low != 0 {
		t.Fatalf("%v: acc has bits set below its %d valid bits: %#x", c, r.nbits, r.acc)
	}
	if r.r > r.w || int(r.nbits) > 8*r.r {
		t.Fatalf("%v: cursor r=%d w=%d nbits=%d", c, r.r, r.w, r.nbits)
	}
	o := newBitReadOracle(r.buf[:r.r])
	o.pos = 8*r.r - int(r.nbits)
	if want, _ := o.readBits(r.nbits); r.acc>>(64-r.nbits) != want {
		t.Fatalf("%v: acc holds %#x, buf holds %#x", c, r.acc>>(64-r.nbits), want)
	}
}

// checkReadRice runs c through ReadRice and through the reference on a second Reader
// and compares them after every partition, then reads the rest of both streams.
func checkReadRice[T ~int32 | ~int64](t *testing.T, c *riceCase) {
	t.Helper()
	got, want := c.reader(), c.reader()
	var rec rangeRecorder
	if c.tap != tapNone {
		got.SetTapper(&rec)
	}
	if c.tap == tapDeferred {
		got.SwitchTapToDeferred()
	}
	if c.prefill {
		got.fill()
		want.fill()
	}
	_, gotErr := got.ReadBits(c.skip)
	_, wantErr := want.ReadBits(c.skip)

	parts := c.parts
	for ; gotErr == nil && wantErr == nil && len(parts) > 0; parts = parts[1:] {
		p := parts[0]
		gotDst, wantDst := make([]T, p.n), make([]T, p.n)
		var gotOver, wantOver bool
		gotOver, gotErr = ReadRice(got, gotDst, p.k)
		wantOver, wantErr = readRiceReference(want, wantDst, p.k)
		if gotOver != wantOver {
			t.Fatalf("%v: %v: over = %v, want %v (err %v)", c, p, gotOver, wantOver, gotErr)
		}
		if !slices.Equal(gotDst, wantDst) {
			t.Fatalf("%v: %v:\n got %d\nwant %d", c, p, gotDst, wantDst)
		}
		if g, w := got.loaded*8-int64(got.nbits), want.loaded*8-int64(want.nbits); g != w || got.BytesRead() != want.BytesRead() {
			t.Fatalf("%v: %v: at bit %d, byte %d; want bit %d, byte %d", c, p, g, got.BytesRead(), w, want.BytesRead())
		}
		checkReaderState(t, c, got)
		// Before any FlushTap, which would hand over bytes the per-byte tap missed.
		if c.tap == tapPerByte && !bytes.Equal(rec.rec, c.data[:got.BytesRead()]) {
			t.Fatalf("%v: %v: tap recorded % x, want % x", c, p, rec.rec, c.data[:got.BytesRead()])
		}
	}
	for gotErr == nil && wantErr == nil {
		var g, w uint64
		g, gotErr = got.ReadBits(13)
		w, wantErr = want.ReadBits(13)
		if g != w {
			t.Fatalf("%v: rest of the stream: got %#x, want %#x", c, g, w)
		}
	}
	// Both sides return plain sentinels, so Is in this direction is identity.
	if !errors.Is(gotErr, wantErr) {
		t.Fatalf("%v: err = %v, want %v", c, gotErr, wantErr)
	}

	switch c.tap {
	case tapPerByte:
		if rec.rangeCalls != 0 {
			t.Fatalf("%v: %d TapBytes calls with a per-byte tap, want 0", c, rec.rangeCalls)
		}
	case tapDeferred:
		got.FlushTap()
		if rec.byteCalls != 0 {
			t.Fatalf("%v: %d TapByte calls with a deferred tap, want 0", c, rec.byteCalls)
		}
		if !bytes.Equal(rec.rec, c.data[:got.BytesRead()]) {
			t.Fatalf("%v: tap recorded % x, want % x", c, rec.rec, c.data[:got.BytesRead()])
		}
	}
}

// writeFolded writes each folded value as a Rice code of parameter k.
func writeFolded(w *Writer, k uint, values []uint64) {
	for _, u := range values {
		w.WriteUnary(u >> k)
		w.WriteBits(u, k)
	}
}

// riceStream writes skip bits and then partitions of parameter k and of a second
// parameter derived from it. They cover short zero runs, runs around the width of
// the accumulator and beyond it, an empty partition and, for k of 24 and more, the
// folded values around 2^32. From k 27 on those symbols fit the bulk loop; below
// that they take the general path.
func riceStream(skip, k uint) ([]byte, []ricePart) {
	w := NewWriter()
	var parts []ricePart
	noise := uint64(k)<<6 | uint64(skip)
	next := func() uint64 {
		noise = noise*6364136223846793005 + 1442695040888963407
		return noise >> 32
	}
	folded := func(k uint, values ...uint64) {
		writeFolded(w, k, values)
		parts = append(parts, ricePart{k, len(values)})
	}
	runs := func(k uint, quotients ...uint64) {
		for i, q := range quotients {
			quotients[i] = q<<k | next()&(1<<k-1)
		}
		folded(k, quotients...)
	}

	w.WriteBits(next(), skip)
	runs(k, 0, 1, 2, 3, 4, 5, 6, 7)
	runs(k)
	if k >= 24 {
		folded(k, 0, 1<<32-1)
		folded(k, 1<<32, 0)
		folded(k, 1<<32-2, 1<<32+1)
	}
	runs((k*7+5)%31, 55, 56, 57, 58, 59, 60, 61, 62, 63, 64, 65)
	runs(k, 1, 300, 0, 2, 0)
	w.WriteBits(next(), 32)
	w.AlignByte()
	return w.Bytes(), parts
}

// TestReadRiceMatchesSymbolReference compares ReadRice with one ReadUnary and one
// ReadBits per symbol: every parameter, start bit offset and cut position, over
// blocks so small that a refill falls at every offset inside a symbol.
func TestReadRiceMatchesSymbolReference(t *testing.T) {
	const maxBlock = minReadBlock + 8
	for k := range uint(31) {
		t.Run(fmt.Sprintf("complete/k %d", k), func(t *testing.T) {
			t.Parallel()
			for skip := range uint(64) {
				data, parts := riceStream(skip, k)
				for block := minReadBlock; block <= maxBlock; block++ {
					for tap := range numTapModes {
						c := &riceCase{data: data, parts: parts, skip: skip, block: block, tap: tap}
						checkReadRice[int32](t, c)
						checkReadRice[int64](t, c)
					}
				}
			}
		})
		t.Run(fmt.Sprintf("cut/k %d", k), func(t *testing.T) {
			t.Parallel()
			data, parts := riceStream(k, k)
			// Walks the tap modes and sources instead of crossing them with every cut.
			variant := int(k)
			for block := minReadBlock; block <= maxBlock; block++ {
				for cut := range data {
					c := &riceCase{
						data: data[:cut], parts: parts, skip: k, block: block,
						tap: variant % numTapModes, source: variant / numTapModes % numSources,
					}
					checkReadRice[int32](t, c)
					checkReadRice[int64](t, c)
					variant++
				}
			}
		})
	}
	t.Run("full accumulator", func(t *testing.T) {
		// Public calls never leave 64 valid bits behind, but fill does. The symbol is
		// exactly 64 bits, and the bytes after it are enough for the bulk loop to run
		// if it does not step aside.
		w := NewWriter()
		w.WriteUnary(55)
		w.WriteBits(0xA5, 8)
		w.WriteBits(^uint64(0), 64)
		w.WriteBits(^uint64(0), 64)
		c := &riceCase{data: w.Bytes(), parts: []ricePart{{8, 1}, {3, 4}}, block: 64, prefill: true}
		checkReadRice[int32](t, c)
	})
}

// longPartition returns n folded values of parameter k. Most quotients are small, as in
// audio. Now and then one makes a group of symbols overrun a topped-up accumulator, or is
// longer than any accumulator.
func longPartition(rng *rand.Rand, n int, k uint) []uint64 {
	values := make([]uint64, n)
	for i := range values {
		q := rng.Uint64N(3)
		switch rng.Uint32N(24) {
		case 0:
			q = 20 + rng.Uint64N(40)
		case 1:
			q = 60 + rng.Uint64N(10)
		}
		values[i] = q<<k | rng.Uint64()&(1<<k-1)
	}
	return values
}

// TestReadRiceLongPartitions compares ReadRice with the reference over partitions long
// enough to run many groups of symbols, leave them at an overlong symbol and come back.
// A second pass cuts each stream at a random byte. dst must then hold nothing from the
// symbol with the error on, although a group may have been decoded past it.
func TestReadRiceLongPartitions(t *testing.T) {
	for k := range uint(31) {
		t.Run(fmt.Sprintf("k %d", k), func(t *testing.T) {
			t.Parallel()
			rng := rand.New(rand.NewPCG(uint64(k), 0))
			for range 80 {
				w := NewWriter()
				c := &riceCase{skip: rng.UintN(58), block: minReadBlock + rng.IntN(4096), tap: rng.IntN(numTapModes)}
				w.WriteBits(rng.Uint64(), c.skip)
				for range 3 {
					values := longPartition(rng, rng.IntN(400), k)
					writeFolded(w, k, values)
					c.parts = append(c.parts, ricePart{k, len(values)})
				}
				w.WriteBits(rng.Uint64(), 40)
				w.AlignByte()
				c.data = w.Bytes()
				checkReadRice[int32](t, c)
				checkReadRice[int64](t, c)
				for range 4 {
					cut := *c
					cut.data = c.data[:rng.IntN(len(c.data)+1)]
					cut.source = rng.IntN(numSources)
					checkReadRice[int32](t, &cut)
				}
			}
		})
	}
}

// FuzzReadRice is TestReadRiceMatchesSymbolReference on arbitrary bytes. spec holds
// two bytes per partition, the parameter and the symbol count.
func FuzzReadRice(f *testing.F) {
	for _, k := range []uint{0, 5, 14, 30} {
		data, parts := riceStream(k, k)
		spec := make([]byte, 0, 2*len(parts))
		for _, p := range parts {
			spec = append(spec, byte(p.k), byte(p.n))
		}
		f.Add(data, spec, uint8(k), uint8(k), uint8(k))
	}
	f.Add(make([]byte, 40), []byte{4, 9}, uint8(3), uint8(0), uint8(2))
	f.Fuzz(func(t *testing.T, data, spec []byte, skip, block, mode uint8) {
		c := &riceCase{
			data: data, skip: uint(skip % 64), block: minReadBlock + int(block),
			tap: int(mode) % numTapModes, source: int(mode) / numTapModes % numSources,
		}
		for ; len(spec) >= 2; spec = spec[2:] {
			c.parts = append(c.parts, ricePart{uint(spec[0] % 31), int(spec[1])})
		}
		checkReadRice[int32](t, c)
		checkReadRice[int64](t, c)
	})
}

// TestHighBitsSeesShiftWrap pins that the bound is taken from the quotient before
// the shift. Both quotients make q<<k wrap to exactly 0 in uint64, so a test of
// the shifted value would see a legal residual. A stream that reaches such a
// quotient needs at least 2 GiB of zero bits, so no ReadRice test can cover it.
func TestHighBitsSeesShiftWrap(t *testing.T) {
	for _, c := range []struct {
		q uint64
		k uint
	}{{1 << 34, 30}, {1 << 50, 14}} {
		if c.q<<c.k != 0 {
			t.Fatalf("q=%d k=%d: q<<k = %d, the row no longer wraps", c.q, c.k, c.q<<c.k)
		}
		if highBits(c.q, c.k) == 0 {
			t.Errorf("highBits(%d, %d) = 0, want nonzero", c.q, c.k)
		}
	}
}
