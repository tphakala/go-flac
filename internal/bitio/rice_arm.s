//go:build arm

#include "textflag.h"

// func readRice32ARM(dst []int32, buf []byte, k uint, acc uint64, nbits uint)
//     (n, pos int, accOut uint64, nbitsOut uint, high uint64)
//
// Preconditions guaranteed by readRice32:
//   len(dst) > 0, len(buf) >= 8, 0 <= k <= 30, 0 <= nbits <= 63
//   acc holds nbits valid bits left-aligned, with zeros below them.
//
// Uses only baseline ARMv5+ instructions (CLZ is ARMv5+, MOVBU is ARMv4+).
// Never touches g=R10, REGTMP=R11, SP=R13, LR=R14, PC=R15.
//
// Register map:
//   R0  = dstPtr (advances by 4 per decoded symbol)
//   R1  = dstEnd (&dst[len(dst)])
//   R2  = bufPtr (advances by 4 per 32-bit big-endian refill)
//   R3  = bufLimit (&buf[len(buf)-4], last offset where a 4-byte load fits)
//   R4  = accHi (top 32 bits of 64-bit accumulator)
//   R5  = accLo (bottom 32 bits of 64-bit accumulator)
//   R6  = nbits (0..63)
//   R7  = k (0..30)
//   R8  = scratch (z / folded u)
//   R9  = scratch (need / temp)
//   R12 = scratch (loaded word / remainder / unfolded val)
TEXT ·readRice32ARM(SB), NOSPLIT, $0-68
	MOVW	dst_base+0(FP), R0
	MOVW	dst_len+4(FP), R1
	ADD	R1<<2, R0, R1			// dstEnd = dst + len(dst)*4
	MOVW	buf_base+12(FP), R2
	MOVW	buf_len+16(FP), R3
	ADD	R2, R3, R3
	SUB	$4, R3, R3			// bufLimit = buf + len(buf) - 4
	MOVW	k+24(FP), R7
	MOVW	acc_lo+28(FP), R5
	MOVW	acc_hi+32(FP), R4
	MOVW	nbits+36(FP), R6

loop:
	CMP	R1, R0
	BEQ	done

	// Top up accumulator with 4 big-endian bytes whenever nbits < 32.
	// Keeping the threshold at < 32 guarantees nbits+32 <= 63.
	CMP	$32, R6
	BHS	decode
	CMP	R3, R2
	BHI	decode				// fewer than 4 bytes left; try remaining bits

	MOVBU	0(R2), R12
	MOVBU	1(R2), R8
	ORR	R12<<8, R8, R12
	MOVBU	2(R2), R8
	ORR	R12<<8, R8, R12
	MOVBU	3(R2), R8
	ORR	R12<<8, R8, R12			// R12 = BigEndian.Uint32(buf[pos:])
	ADD	$4, R2

	// Shift w into (accHi:accLo) at bit offset nbits (0..31).
	CMP	$0, R6
	BEQ	topup_empty
	RSB	$32, R6, R9			// R9 = 32 - nbits (1..31)
	ORR	R12>>R6, R4, R4
	ORR	R12<<R9, R5, R5
	ADD	$32, R6
	B	decode

topup_empty:
	MOVW	R12, R4
	MOVW	$0, R5
	MOVW	$32, R6

decode:
	// Count leading zeros in accHi.
	CLZ	R4, R8				// z = clz(accHi) (0..32)
	ADD	$1, R8, R9
	ADD	R7, R9, R9			// need = z + 1 + k

	// Must have: need <= 32 AND need <= nbits.
	// (If need > 32, either z==32 or the symbol spans >32 bits; hand off to Go.)
	CMP	$32, R9
	BHI	done
	CMP	R6, R9
	BHI	done

	// Because CLZ(R4) == z and need <= 32, all bits above the stop bit in
	// R4>>(32-need) are zero, so R12 = (1<<k) | rem. Adding (z-1)<<k (mod 2^32,
	// valid for z == 0 and k == 0 too) yields u = (z<<k) | rem while preserving R9.
	RSB	$32, R9, R12			// 32 - need (0..31)
	MOVW	R4>>R12, R12			// (1 << k) | rem
	SUB	$1, R8, R8			// z - 1
	ADD	R8<<R7, R12, R8			// u = (z << k) | rem

unfold:
	// Zigzag unfold: val = (u >> 1) ^ -(u & 1)
	AND	$1, R8, R12
	RSB	$0, R12, R12			// -(u & 1)
	EOR	R8>>1, R12, R12			// val
	MOVW.P	R12, 4(R0)

	// Consume `need` bits (1..32) from 64-bit (accHi:accLo).
	SUB	R9, R6, R6			// nbits -= need
	CMP	$32, R9
	BEQ	consume_32
	RSB	$32, R9, R8			// R8 = 32 - need (1..31)
	MOVW	R4<<R9, R4
	ORR	R5>>R8, R4, R4
	MOVW	R5<<R9, R5
	B	loop

consume_32:
	MOVW	R5, R4
	MOVW	$0, R5
	B	loop

done:
	MOVW	dst_base+0(FP), R8
	SUB	R8, R0, R0
	MOVW	R0>>2, R0
	MOVW	R0, n+40(FP)

	MOVW	buf_base+12(FP), R8
	SUB	R8, R2, R2
	MOVW	R2, pos+44(FP)

	MOVW	R5, accOut_lo+48(FP)
	MOVW	R4, accOut_hi+52(FP)
	MOVW	R6, nbitsOut+56(FP)
	MOVW	$0, R8
	MOVW	R8, high_lo+60(FP)
	MOVW	R8, high_hi+64(FP)
	RET
