//go:build arm64

#include "textflag.h"

// TOPUP loads the next 8 bytes, tops the accumulator R6 up to 56..63 valid bits (R7) and
// moves R2 past the whole bytes that fit. The bits below the valid ones are then a preview
// of the next byte, which the next load puts in the same place again.
#define TOPUP \
	MOVD (R2), R10       \
	EOR  $63, R7, R11    \
	REV  R10, R10        \
	ADD  R11>>3, R2, R2  \
	LSR  R7, R10, R10    \
	ORR  $56, R7, R7     \
	ORR  R10, R6, R6

// The symbols of a group are decoded in steps that overlap. FIRST begins symbol 0: z gets
// the number of its zeros, R12 their part of the folded value, z<<k, and R14 the
// accumulator rotated past the symbol, which leaves the remainder at the bottom.
#define FIRST(z) \
	CLZ  R6, z         \
	SUB  z, R5, R11    \
	ROR  R11, R6, R14  \
	LSL  R4, z, R12

// STEP finishes the symbol with z zeros and begins the next one, zn. It adds z to bits,
// which goes to R19, and unfolds the value into val.
#define STEP(z, zn, bits, val) \
	CLZ  R14, zn            \
	AND  R9, R14, R15       \
	ADD  z, bits, R19       \
	SUB  zn, R5, R11        \
	ADD  R12, R15, R15      \
	ROR  R11, R14, R14      \
	SBFX $0, R15, $1, val   \
	LSL  R4, zn, R12        \
	EOR  R15>>1, val, val

// LAST finishes the last symbol and compares the bits the group took with the valid ones.
#define LAST(z, val) \
	AND  R9, R14, R15      \
	ADD  z, R19, R19       \
	ADD  R12, R15, R15     \
	CMP  R7, R19           \
	SBFX $0, R15, $1, val  \
	EOR  R15>>1, val, val

// func readRice32ARM64(dst []int32, buf []byte, k uint, acc uint64, nbits uint) (n, pos int, accOut uint64, nbitsOut uint, high uint64)
//
// Where it can, it decodes a group of symbols for every top-up and checks only once that
// the accumulator held them all: 4 symbols up to k = 10, which leaves 12 of the 56 bits to
// their quotients, and 3 up to k = 15, which leaves 8. In recordings of music and of birds
// at most 0.7% of the groups did not fit. Such a group is decoded again one symbol at a
// time, and so are the symbols of a larger k and the last few of dst, too few for a group.
//
// In a group the accumulator is rotated, not shifted: the bits of a symbol come out at the
// bottom, where a mask leaves its remainder. The zeros counted past the last valid bit
// then depend on bits already used, but only in a group that is rejected anyway. A folded
// value of a group cannot reach 2^32: its quotient is at most 63 and k at most 15.
//
// R0 = next dst, R1 = end of dst, R2 = next byte, R3 = last byte a load may start at,
// R4 = k, R5 = -(k+1), R6 = accumulator, R7 = its valid bits, R8 = high, R9 = (1<<k)-1,
// R20 = groups left, R21 = symbols in a group, R22 = R21*(k+1), the bits of a group without
// its zeros. R10..R15 and R19 are scratch; R23..R26 hold the values of a group.
TEXT ·readRice32ARM64(SB), NOSPLIT, $0-112
	MOVD dst_base+0(FP), R0
	MOVD dst_len+8(FP), R1
	ADD  R1<<2, R0, R1
	MOVD buf_base+24(FP), R2
	MOVD buf_len+32(FP), R3
	ADD  R2, R3, R3
	SUB  $8, R3, R3
	MOVD k+48(FP), R4
	MOVD acc+56(FP), R6
	MOVD nbits+64(FP), R7
	MOVD $1, R9
	LSL  R4, R9, R9
	SUB  $1, R9, R9
	MVN  R4, R5
	MOVD ZR, R8
	MOVD $4, R21
	CMP  $10, R4
	BLS  sized
	MOVD $3, R21
sized:
	ADD  $1, R4, R22
	MUL  R21, R22, R22

next:
	// Continue with groups: as many as dst has room for, and no more than the bytes that
	// are left allow, because a top-up moves on by at most 7.
	CMP  $15, R4
	BHI  single
	SUB  R0, R1, R20
	LSR  $2, R20, R20
	UDIV R21, R20, R20
	SUBS R2, R3, R10
	BLT  done
	LSR  $3, R10, R10
	ADD  $1, R10, R10
	CMP  R10, R20
	CSEL HI, R10, R20, R20
	CBZ  R20, single
	CMP  $4, R21
	BNE  three

four:
	TOPUP
	FIRST(R10)
	STEP(R10, R13, R22, R23)
	STEP(R13, R10, R19, R24)
	STEP(R10, R13, R19, R25)
	LAST(R13, R26)
	BHI  recheck                     // the group took more bits than there were
	LSL  R19, R6, R6
	SUB  R19, R7, R7
	STPW.P (R23, R24), 8(R0)
	SUB  $1, R20, R20
	STPW.P (R25, R26), 8(R0)
	CBNZ R20, four
	B    next

three:
	TOPUP
	FIRST(R10)
	STEP(R10, R13, R22, R23)
	STEP(R13, R10, R19, R24)
	LAST(R10, R25)
	BHI  recheck
	LSL  R19, R6, R6
	SUB  R19, R7, R7
	STPW.P (R23, R24), 8(R0)
	SUB  $1, R20, R20
	MOVW.P R25, 4(R0)
	CBNZ R20, three
	B    next

single:
	CMP  R3, R2
	BGT  done
	CMP  R1, R0
	BEQ  done
	TOPUP
recheck:
	CLZ  R6, R10
	SUB  R10, R5, R11
	NEG  R11, R12
	CMP  R7, R12
	BHI  done                        // longer than a topped-up accumulator
	B    decode
symbol:
	CLZ  R6, R10
	SUB  R10, R5, R11                // minus the bits of this symbol
	NEG  R11, R12
	CMP  R7, R12
	BHI  next
decode:
	LSR  R11, R6, R13                // its bits, at the bottom
	SUB  R12, R7, R7
	LSL  R12, R6, R6
	AND  R9, R13, R13
	LSL  R4, R10, R10
	ADD  R10, R13, R13               // folded value
	ORR  R13, R8, R8
	SBFX $0, R13, $1, R14
	EOR  R13>>1, R14, R14
	MOVW.P R14, 4(R0)
	CMP  R1, R0
	BNE  symbol

done:
	MOVD dst_base+0(FP), R10
	SUB  R10, R0, R0
	LSR  $2, R0, R0
	MOVD R0, n+72(FP)
	MOVD buf_base+24(FP), R10
	SUB  R10, R2, R2
	MOVD R2, pos+80(FP)
	MOVD R6, accOut+88(FP)
	MOVD R7, nbitsOut+96(FP)
	MOVD R8, high+104(FP)
	RET

// APPEND adds the low len bits of code, at most 56, to the pending bits in R6 and stores
// all whole bytes. R7 counts the pending bits and is below 8 on entry and on exit. Bits of
// R6 above them hold anything: the shift before the store drops them.
#define APPEND(code, len, t) \
	LSL  len, R6, R6    \
	ADD  len, R7, R7    \
	ORR  code, R6, R6   \
	NEG  R7, t          \
	LSL  t, R6, t       \
	REV  t, t           \
	MOVD t, (R2)        \
	ADD  R7>>3, R2, R2  \
	AND  $7, R7, R7

// func writeRice32NEON(res []int32, buf []byte, k uint, pend uint64, npend uint) (n, pos int, pendOut uint64, npendOut uint)
//
// The comment of writeRiceBlocks describes the contract and the steps.
//
// R0 = next residual, R1 = last start of a block, R2 = next byte, R3 = last start with room
// for a block, R4 = k, R6 = pending bits, R7 = their count. V26..V31 are constants.
TEXT ·writeRice32NEON(SB), NOSPLIT, $0-104
	MOVD res_base+0(FP), R0
	MOVD res_len+8(FP), R1
	ADD  R1<<2, R0, R1
	SUB  $32, R1, R1
	MOVD buf_base+24(FP), R2
	MOVD buf_len+32(FP), R3
	ADD  R2, R3, R3
	SUB  $32, R3, R3                 // four stores of 8 bytes, each at most 7 after the last
	MOVD k+48(FP), R4
	MOVD pend+56(FP), R6
	MOVD npend+64(FP), R7

	NEG  R4, R8
	VDUP R8, V31.S4                  // -k
	ADD  $1, R4, R8
	VDUP R8, V30.S4                  // k+1
	MOVD $1, R8
	LSL  R4, R8, R8
	VDUP R8, V29.S4                  // 1<<k, the stop bit
	SUB  $1, R8, R8
	VDUP R8, V28.S4                  // (1<<k)-1
	MOVD $0xFFFFFFFF, R8
	VDUP R8, V27.D2                  // low word of every 64-bit lane
	MOVD $64, R8
	VDUP R8, V26.S4

block:
	CMP  R1, R0
	BGT  done
	CMP  R3, R2
	BGT  done
	VLD1 (R0), [V0.S4, V1.S4]
	VADD V0.S4, V0.S4, V2.S4
	VADD V1.S4, V1.S4, V3.S4
	VSSHR $31, V0.S4, V0.S4
	VSSHR $31, V1.S4, V1.S4
	VEOR V2.B16, V0.B16, V0.B16      // zigzag
	VEOR V3.B16, V1.B16, V1.B16
	VUSHL V31.S4, V0.S4, V2.S4
	VUSHL V31.S4, V1.S4, V3.S4
	VUMIN V26.S4, V2.S4, V2.S4       // quotient; from 64 on a code is too long either way,
	VUMIN V26.S4, V3.S4, V3.S4       // and the clamp keeps the lengths below from wrapping
	VBIF V28.B16, V29.B16, V0.B16    // code
	VBIF V28.B16, V29.B16, V1.B16
	VADD V30.S4, V2.S4, V2.S4        // length
	VADD V30.S4, V3.S4, V3.S4

	VUSHR $32, V2.D2, V4.D2          // lengths and codes of the odd lanes
	VUSHR $32, V3.D2, V5.D2
	VUSHR $32, V0.D2, V6.D2
	VUSHR $32, V1.D2, V7.D2
	VAND V27.B16, V0.B16, V0.B16
	VAND V27.B16, V1.B16, V1.B16
	VUSHL V4.D2, V0.D2, V0.D2
	VUSHL V5.D2, V1.D2, V1.D2
	VORR V6.B16, V0.B16, V0.B16      // four pairs
	VORR V7.B16, V1.B16, V1.B16
	VADDP V3.S4, V2.S4, V2.S4        // and their lengths

	CMP  $11, R4                     // above that, four codes rarely fit 56 bits
	BHI  pairs

	VTRN1 V1.D2, V0.D2, V3.D2
	VTRN2 V1.D2, V0.D2, V4.D2
	VUSHR $32, V2.D2, V5.D2
	VUSHL V5.D2, V3.D2, V3.D2
	VORR V4.B16, V3.B16, V3.B16      // two groups of four
	VADDP V2.S4, V2.S4, V5.S4
	VMOV V5.D[0], R9
	VMOV V3.D[0], R10
	VMOV V3.D[1], R12
	LSR  $32, R9, R13
	MOVWU R9, R11
	CMP  $56, R11
	BHI  pairs
	CMP  $56, R13
	BHI  pairs
	APPEND(R10, R11, R14)
	APPEND(R12, R13, R14)
	ADD  $32, R0, R0
	B    block

pairs:
	VMOV V2.D[0], R9
	VMOV V2.D[1], R15
	MOVWU R9, R11
	LSR  $32, R9, R13
	MOVWU R15, R8
	LSR  $32, R15, R15
	CMP  $56, R11
	BHI  done
	CMP  $56, R13
	BHI  done
	CMP  $56, R8
	BHI  done
	CMP  $56, R15
	BHI  done
	VMOV V0.D[0], R10
	VMOV V0.D[1], R12
	APPEND(R10, R11, R14)
	APPEND(R12, R13, R14)
	VMOV V1.D[0], R10
	VMOV V1.D[1], R12
	APPEND(R10, R8, R14)
	APPEND(R12, R15, R14)
	ADD  $32, R0, R0
	B    block

done:
	MOVD res_base+0(FP), R8
	SUB  R8, R0, R0
	LSR  $2, R0, R0
	MOVD R0, n+72(FP)
	MOVD buf_base+24(FP), R8
	SUB  R8, R2, R2
	MOVD R2, pos+80(FP)
	MOVD R6, pendOut+88(FP)
	MOVD R7, npendOut+96(FP)
	RET
