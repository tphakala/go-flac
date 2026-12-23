package bitio

import (
	"bytes"
	"encoding/binary"
	"testing"
)

func FuzzReadBits(f *testing.F) {
	f.Add([]byte{0x00})
	f.Add([]byte{0xFF, 0xAB, 0x12, 0x34})
	f.Fuzz(func(t *testing.T, data []byte) {
		r := NewReader(bytes.NewReader(data))
		// Drain in mixed widths; must never panic, only error at EOF.
		for {
			if _, err := r.ReadBits(7); err != nil {
				break
			}
			if _, err := r.ReadUnary(); err != nil {
				break
			}
			if _, err := r.ReadSigned(13); err != nil {
				break
			}
		}
	})
}

// FuzzWriteRice runs checkWriteRiceKernel on arbitrary residuals.
func FuzzWriteRice(f *testing.F) {
	mixed := bytes.Repeat([]byte{0x01, 0x80, 0xFF, 0x7F, 0x34, 0x12, 0, 0x80, 0xFE}, 40)
	f.Add(mixed, uint8(0), uint8(0), uint8(1), uint16(0))
	f.Add(mixed, uint8(5), uint8(13), uint8(2), uint16(4096))
	f.Add(mixed, uint8(11), uint8(63), uint8(3), uint16(100))
	f.Add(mixed, uint8(20), uint8(7), uint8(8), uint16(700))
	f.Add(mixed, uint8(30), uint8(1), uint8(2), uint16(33))
	f.Fuzz(func(t *testing.T, raw []byte, param, fill, spread uint8, room uint16) {
		k := uint(param % 31)
		// The quotients stay below 1<<(spread%9): without a bound, a small parameter
		// writes hundreds of megabytes.
		drop := 32 - min(32, k+uint(spread%9))
		res := make([]int32, len(raw)/4)
		for i := range res {
			res[i] = int32(binary.LittleEndian.Uint32(raw[4*i:])) >> drop
		}
		checkWriteRiceKernel(t, res, k, uint(fill%64), int(room))
	})
}
