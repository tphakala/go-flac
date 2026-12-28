package crc

import (
	"math/rand"
	"testing"
)

func TestCRC8Check(t *testing.T) {
	var c uint8
	for _, b := range []byte("123456789") {
		c = Update8(c, b)
	}
	if c != 0xF4 {
		t.Fatalf("CRC-8 check = %#x, want 0xF4", c)
	}
}

func TestCRC16Check(t *testing.T) {
	var c uint16
	for _, b := range []byte("123456789") {
		c = Update16(c, b)
	}
	if c != 0xFEE8 {
		t.Fatalf("CRC-16 check = %#x, want 0xFEE8", c)
	}
}

func TestChecksumHelpers(t *testing.T) {
	if got := Checksum8([]byte("123456789")); got != 0xF4 {
		t.Fatalf("Checksum8 = %#x", got)
	}
	if got := Checksum16([]byte("123456789")); got != 0xFEE8 {
		t.Fatalf("Checksum16 = %#x", got)
	}
}

// TestBulkCRC16MatchesScalar checks Checksum16, and Update16Bytes from a start value, against
// one Update16 per byte.
func TestBulkCRC16MatchesScalar(t *testing.T) {
	r := rand.New(rand.NewSource(1))
	// Both functions delegate to the SIMD crc kernel; these lengths straddle the
	// 16-byte fold stride, the fold threshold, and odd tails so both the folded
	// path and the scalar fallback are exercised against the byte-at-a-time loop.
	for _, n := range []int{0, 1, 7, 8, 9, 15, 16, 17, 23, 31, 32, 33, 47, 48, 64, 255, 4096, 4097, 4111} {
		buf := make([]byte, n)
		r.Read(buf)
		start := uint16(r.Uint32())
		sum, cont := uint16(0), start
		for _, b := range buf {
			sum, cont = Update16(sum, b), Update16(cont, b)
		}
		if got := Checksum16(buf); got != sum {
			t.Errorf("n=%d: Checksum16=%#04x want %#04x", n, got, sum)
		}
		if got := Update16Bytes(start, buf); got != cont {
			t.Errorf("n=%d: Update16Bytes(%#04x)=%#04x want %#04x", n, start, got, cont)
		}
	}
}

func BenchmarkChecksum16(b *testing.B) {
	buf := make([]byte, 16384)
	for i := range buf {
		buf[i] = byte(i)
	}
	b.SetBytes(int64(len(buf)))
	for b.Loop() {
		_ = Checksum16(buf)
	}
}
