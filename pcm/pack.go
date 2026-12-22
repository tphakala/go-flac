package pcm

import "encoding/binary"

// deinterleaveSamples fills ch[c][:blockSize] from src, which must hold exactly
// blockSize*nch*bytesPS bytes of interleaved little-endian two's-complement PCM.
// It is the exact inverse of appendPacked, so re-packing the result reproduces src.
//
// 16-bit PCM (CD audio, the 48 kHz capture path) is the overwhelmingly common
// case and 24-bit PCM the usual high-resolution one, so mono and stereo at those
// widths take widened-load fast paths; every other width and channel count uses
// the generic byte unpacker. The fast paths produce the same int32 values as the
// generic path.
func deinterleaveSamples(ch [][]int32, src []byte, blockSize, nch, bytesPS int) {
	switch {
	case bytesPS == 2 && nch == 1:
		deinterleave16Mono(ch[0], src, blockSize)
	case bytesPS == 2 && nch == 2:
		deinterleave16Stereo(ch[0], ch[1], src, blockSize)
	case bytesPS == 3 && nch == 1:
		deinterleave24Mono(ch[0], src, blockSize)
	case bytesPS == 3 && nch == 2:
		deinterleave24Stereo(ch[0], ch[1], src, blockSize)
	default:
		deinterleaveSamplesGeneric(ch, src, blockSize, nch, bytesPS)
	}
}

// deinterleave16Mono fills dst[:n] from n consecutive little-endian int16
// samples in src, sign-extending each to int32. It reads four samples per 64-bit
// load so the compiler emits one widened move instead of eight byte loads, then
// finishes the remainder one sample at a time. Reslicing src to its exact length
// up front lets the compiler prove the indexed loads are in range.
func deinterleave16Mono(dst []int32, src []byte, n int) {
	dst = dst[:n]
	src = src[:2*n]
	i := 0
	for ; i+4 <= n; i += 4 {
		w := binary.LittleEndian.Uint64(src[2*i:])
		dst[i] = int32(int16(w))
		dst[i+1] = int32(int16(w >> 16))
		dst[i+2] = int32(int16(w >> 32))
		dst[i+3] = int32(int16(w >> 48))
	}
	for ; i < n; i++ {
		dst[i] = int32(int16(binary.LittleEndian.Uint16(src[2*i:])))
	}
}

// deinterleave16Stereo splits 2*n interleaved little-endian int16 samples
// (L0,R0,L1,R1,...) into left[:n] and right[:n], sign-extending each to int32.
// It consumes two stereo frames per 64-bit load and handles a final odd frame
// with a 32-bit-load tail.
func deinterleave16Stereo(left, right []int32, src []byte, n int) {
	left = left[:n]
	right = right[:n]
	src = src[:4*n]
	i := 0
	for ; i+2 <= n; i += 2 {
		w := binary.LittleEndian.Uint64(src[4*i:])
		left[i] = int32(int16(w))
		right[i] = int32(int16(w >> 16))
		left[i+1] = int32(int16(w >> 32))
		right[i+1] = int32(int16(w >> 48))
	}
	for ; i < n; i++ {
		w := binary.LittleEndian.Uint32(src[4*i:])
		left[i] = int32(int16(w))
		right[i] = int32(int16(w >> 16))
	}
}

// deinterleave24Mono fills dst[:n] from n consecutive little-endian 24-bit
// samples in src, sign-extending each to int32. Two samples come from each 64-bit
// load, whose last two bytes belong to the next pair, so the loop stops while a
// full load is still inside src and the tail reads one sample at a time.
func deinterleave24Mono(dst []int32, src []byte, n int) {
	dst = dst[:n]
	src = src[:3*n]
	i := 0
	for ; 3*i+8 <= len(src); i += 2 {
		w := binary.LittleEndian.Uint64(src[3*i:])
		dst[i] = int32(uint32(w)<<8) >> 8
		dst[i+1] = int32(uint32(w>>16)) >> 8
	}
	for ; i < n; i++ {
		dst[i] = le24(src[3*i:])
	}
}

// deinterleave24Stereo splits 2*n interleaved little-endian 24-bit samples
// (L0,R0,L1,R1,...) into left[:n] and right[:n], sign-extending each to int32. It
// takes one stereo frame per 64-bit load; the last frame has only its own 6 bytes
// left, so the tail reads it.
func deinterleave24Stereo(left, right []int32, src []byte, n int) {
	left = left[:n]
	right = right[:n]
	src = src[:6*n]
	i := 0
	for ; 6*i+8 <= len(src); i++ {
		w := binary.LittleEndian.Uint64(src[6*i:])
		left[i] = int32(uint32(w)<<8) >> 8
		right[i] = int32(uint32(w>>16)) >> 8
	}
	for ; i < n; i++ {
		left[i] = le24(src[6*i:])
		right[i] = le24(src[6*i+3:])
	}
}

// le24 returns the little-endian 24-bit sample at the start of b, sign-extended.
func le24(b []byte) int32 {
	_ = b[2]
	return int32(uint32(b[0])<<8|uint32(b[1])<<16|uint32(b[2])<<24) >> 8
}

// deinterleaveSamplesGeneric is the byte-at-a-time unpacker for the sample
// widths and channel counts the fast paths above do not cover.
func deinterleaveSamplesGeneric(ch [][]int32, src []byte, blockSize, nch, bytesPS int) {
	idx := 0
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

// packLE16Mono writes src[:n] as n consecutive little-endian int16 samples into
// dst, four samples per 64-bit store so the compiler emits one widened move
// instead of eight byte writes, then finishes the remainder one sample at a time.
// It is the exact inverse of deinterleave16Mono and the widened analogue of
// appendPacked's scalar 16-bit mono store. dst must hold at least 2*n bytes.
//
// Each sample is truncated to its low 16 bits via a uint16 cast BEFORE widening,
// matching the scalar store: without that cast a negative int32 would sign-extend
// into the neighboring sample's bytes. The shifts and PutUint64 are value-based
// and little-endian on every architecture, so the bytes are identical to the
// scalar store on all hosts, not only little-endian ones.
func packLE16Mono(dst []byte, src []int32, n int) {
	dst = dst[:2*n]
	src = src[:n]
	i := 0
	for ; i+4 <= n; i += 4 {
		w := uint64(uint16(src[i])) | uint64(uint16(src[i+1]))<<16 |
			uint64(uint16(src[i+2]))<<32 | uint64(uint16(src[i+3]))<<48
		binary.LittleEndian.PutUint64(dst[2*i:], w)
	}
	for ; i < n; i++ {
		binary.LittleEndian.PutUint16(dst[2*i:], uint16(src[i]))
	}
}

// packLE16Stereo interleaves left[:n] and right[:n] as little-endian int16 pairs
// (L0,R0,L1,R1,...) into dst, two stereo frames per 64-bit store, with a 32-bit
// store for a final odd frame. It is the exact inverse of deinterleave16Stereo and
// the widened analogue of appendPacked's scalar 16-bit stereo store. dst must hold
// at least 4*n bytes. The uint16 casts truncate before widening for the same
// sign-bleed reason as packLE16Mono, so output matches the scalar store on all
// architectures.
func packLE16Stereo(dst []byte, left, right []int32, n int) {
	dst = dst[:4*n]
	left = left[:n]
	right = right[:n]
	i := 0
	for ; i+2 <= n; i += 2 {
		w := uint64(uint16(left[i])) | uint64(uint16(right[i]))<<16 |
			uint64(uint16(left[i+1]))<<32 | uint64(uint16(right[i+1]))<<48
		binary.LittleEndian.PutUint64(dst[4*i:], w)
	}
	for ; i < n; i++ {
		binary.LittleEndian.PutUint32(dst[4*i:], uint32(uint16(left[i]))|uint32(uint16(right[i]))<<16)
	}
}

// packLE24Mono writes src[:n] as n consecutive little-endian 24-bit samples into
// dst, two samples per packLE24Pair and an odd last one byte by byte. It is the
// widened analogue of appendPacked's scalar 24-bit store. dst must hold at least 3*n
// bytes.
func packLE24Mono(dst []byte, src []int32, n int) {
	dst = dst[:3*n]
	src = src[:n]
	i := 0
	for ; i+2 <= n; i += 2 {
		packLE24Pair(dst[3*i:], src[i], src[i+1])
	}
	if i < n {
		v := uint32(src[i])
		dst[3*i] = byte(v)
		dst[3*i+1] = byte(v >> 8)
		dst[3*i+2] = byte(v >> 16)
	}
}

// packLE24Stereo interleaves left[:n] and right[:n] as little-endian 24-bit pairs
// (L0,R0,L1,R1,...) into dst, one packLE24Pair per stereo frame. dst must hold at
// least 6*n bytes.
func packLE24Stereo(dst []byte, left, right []int32, n int) {
	dst = dst[:6*n]
	left = left[:n]
	right = right[:n]
	for i := range left {
		packLE24Pair(dst[6*i:], left[i], right[i])
	}
}

// packLE24Pair writes the low 24 bits of a and then of b, little-endian, into
// dst[:6]. One 32-bit and one 16-bit store cover the 6 bytes exactly, so nothing
// past them is written. A 64-bit store is not used: on 32-bit x86 it was slower than
// writing byte by byte. The mask on a and the left shift of b drop the bits above
// the 24th, so a negative sample does not sign-extend into its neighbour.
func packLE24Pair(dst []byte, a, b int32) {
	dst = dst[:6]
	binary.LittleEndian.PutUint32(dst, uint32(a)&0xFFFFFF|uint32(b)<<24)
	binary.LittleEndian.PutUint16(dst[4:], uint16(uint32(b)>>8))
}
