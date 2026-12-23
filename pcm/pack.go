package pcm

import (
	"github.com/tphakala/go-flac/internal/frame"
	simdi32 "github.com/tphakala/simd/i32"
)

// deinterleaveSamples fills the channels of ch, one or more of the same length, from src,
// which must hold exactly their samples as interleaved little-endian two's-complement PCM of
// bytesPS bytes each. simd stops at the end of the shortest slice without a word. It is the
// exact inverse of appendPacked, so re-packing the result reproduces src.
//
// 16-bit PCM (CD audio, the 48 kHz capture path) is the overwhelmingly common
// case and 24-bit PCM the usual high-resolution one, so simd unpacks mono and
// stereo at those widths. Every other width and channel count uses the generic
// byte unpacker, which gives the same int32 values.
func deinterleaveSamples(ch [][]int32, src []byte, bytesPS int) {
	nch := len(ch)
	switch {
	case bytesPS == 2 && nch == 1:
		simdi32.UnpackInt16LE(ch[0], src)
	case bytesPS == 2 && nch == 2:
		simdi32.Deinterleave2Int16LE(ch[0], ch[1], src)
	case bytesPS == 3 && nch == 1:
		simdi32.UnpackInt24LE(ch[0], src)
	case bytesPS == 3 && nch == 2:
		simdi32.Deinterleave2Int24LE(ch[0], ch[1], src)
	default:
		deinterleaveSamplesGeneric(ch, src, bytesPS)
	}
}

// deinterleaveSamplesGeneric is the byte-at-a-time unpacker for the sample
// widths and channel counts that simd has no function for.
func deinterleaveSamplesGeneric(ch [][]int32, src []byte, bytesPS int) {
	blockSize, nch, idx := len(ch[0]), len(ch), 0
	switch bytesPS {
	case 1:
		for i := range blockSize {
			for c := range nch {
				ch[c][i] = int32(int8(src[idx]))
				idx++
			}
		}
	case 2:
		for i := range blockSize {
			for c := range nch {
				ch[c][i] = int32(int16(uint16(src[idx]) | uint16(src[idx+1])<<8))
				idx += 2
			}
		}
	case 3:
		for i := range blockSize {
			for c := range nch {
				u := uint32(src[idx]) | uint32(src[idx+1])<<8 | uint32(src[idx+2])<<16
				if u&0x800000 != 0 {
					u |= 0xFF000000 // sign-extend bit 23
				}
				ch[c][i] = int32(u)
				idx += 3
			}
		}
	default: // 4
		for i := range blockSize {
			for c := range nch {
				ch[c][i] = int32(uint32(src[idx]) | uint32(src[idx+1])<<8 |
					uint32(src[idx+2])<<16 | uint32(src[idx+3])<<24)
				idx += 4
			}
		}
	}
}

// appendPacked appends the frame's interleaved little-endian PCM to dst. It grows
// dst once to the exact size and writes by index, so a warmed-up reused buffer
// packs each frame with no further allocation or per-byte append overhead.
func appendPacked(dst []byte, fr *frame.Frame, bytesPS int) []byte {
	nch := len(fr.Channels)
	oldLen := len(dst)
	newLen := oldLen + fr.BlockSize*nch*bytesPS
	if cap(dst) < newLen {
		grown := make([]byte, newLen)
		copy(grown, dst)
		dst = grown
	} else {
		dst = dst[:newLen]
	}
	idx := oldLen
	// Specialize on the byte width (1..4 for all FLAC bit depths) so the inner
	// loop and variable shift drop out of the per-sample hot path.
	switch bytesPS {
	case 1:
		for i := range fr.BlockSize {
			for ch := range nch {
				dst[idx] = byte(fr.Channels[ch][i])
				idx++
			}
		}
	case 2:
		// simd packs mono and stereo, a scalar store other channel counts. Both drop the
		// bits above the sample width.
		switch nch {
		case 1:
			simdi32.PackInt16LE(dst[oldLen:], fr.Channels[0])
		case 2:
			simdi32.Interleave2Int16LE(dst[oldLen:], fr.Channels[0], fr.Channels[1])
		default:
			for i := range fr.BlockSize {
				for ch := range nch {
					v := uint16(fr.Channels[ch][i])
					dst[idx] = byte(v)
					dst[idx+1] = byte(v >> 8)
					idx += 2
				}
			}
		}
	case 3:
		// As in the 16-bit case.
		switch nch {
		case 1:
			simdi32.PackInt24LE(dst[oldLen:], fr.Channels[0])
		case 2:
			simdi32.Interleave2Int24LE(dst[oldLen:], fr.Channels[0], fr.Channels[1])
		default:
			for i := range fr.BlockSize {
				for ch := range nch {
					v := uint32(fr.Channels[ch][i])
					dst[idx] = byte(v)
					dst[idx+1] = byte(v >> 8)
					dst[idx+2] = byte(v >> 16)
					idx += 3
				}
			}
		}
	case 4:
		for i := range fr.BlockSize {
			for ch := range nch {
				v := uint32(fr.Channels[ch][i])
				dst[idx] = byte(v)
				dst[idx+1] = byte(v >> 8)
				dst[idx+2] = byte(v >> 16)
				dst[idx+3] = byte(v >> 24)
				idx += 4
			}
		}
	default:
		for i := range fr.BlockSize {
			for ch := range nch {
				v := uint32(fr.Channels[ch][i])
				for b := range bytesPS {
					dst[idx] = byte(v >> (uint(b) * 8))
					idx++
				}
			}
		}
	}
	return dst
}
