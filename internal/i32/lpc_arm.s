//go:build arm

#include "textflag.h"

// func lpcRestoreAsm(out, res, coeffs unsafe.Pointer, n, order int, shift uint32)
//
// Computes, for i = order .. n-1:
//   acc = sum_{j=0}^{order-1} int64(coeffs[j]) * int64(out[i-1-j])
//   out[i] = res[i] + int32(acc >> shift)
//
// Preconditions guaranteed by lpcRestoreI32:
//   order >= 1, n > order, 0 <= shift < 32
//   out[0:order] already holds warm-up samples.
//
// Uses only baseline ARMv3M+ instructions (MULAL is signed SMLAL).
// Register map (never touches g=R10, REGTMP=R11, SP=R13, LR=R14, PC=R15):
//   R0, R1 : coeff / sample temps (and shift temps at store)
//   R2     : coeffs base pointer
//   R3     : j (inner loop counter, reloaded from order+16(FP) per sample)
//   R4     : outPtr (&out[i])
//   R5     : resPtr (&res[i])
//   R6     : accLo
//   R7     : accHi
//   R8     : cPtr (&coeffs[j])
//   R9     : sPtr (&out[i-1-j])
//   R12    : remaining (outer loop counter)
TEXT ·lpcRestoreAsm(SB), NOSPLIT, $0-24
	MOVW	out+0(FP), R4
	MOVW	res+4(FP), R5
	MOVW	coeffs+8(FP), R2
	MOVW	n+12(FP), R12
	MOVW	order+16(FP), R3

	SUB	R3, R12			// remaining = n - order
	ADD	R3<<2, R4		// outPtr = &out[order]
	ADD	R3<<2, R5		// resPtr = &res[order]

outer:
	MOVW	$0, R6			// accLo = 0
	MOVW	$0, R7			// accHi = 0
	MOVW	R2, R8			// cPtr = coeffs
	SUB	$4, R4, R9		// sPtr = &out[i-1]
	MOVW	order+16(FP), R3	// j = order (>= 1)

	CMP	$4, R3
	BLT	inner1

inner4:
	MOVW.P	4(R8), R0
	MOVW.P	-4(R9), R1
	MULAL	R0, R1, (R7, R6)

	MOVW.P	4(R8), R0
	MOVW.P	-4(R9), R1
	MULAL	R0, R1, (R7, R6)

	MOVW.P	4(R8), R0
	MOVW.P	-4(R9), R1
	MULAL	R0, R1, (R7, R6)

	MOVW.P	4(R8), R0
	MOVW.P	-4(R9), R1
	MULAL	R0, R1, (R7, R6)

	SUB	$4, R3
	CMP	$4, R3
	BGE	inner4

	CMP	$0, R3
	BEQ	store

inner1:
	MOVW.P	4(R8), R0
	MOVW.P	-4(R9), R1
	MULAL	R0, R1, (R7, R6)
	SUB.S	$1, R3
	BNE	inner1

store:
	MOVW	shift+20(FP), R0
	CMP	$0, R0
	BEQ	shift_done
	RSB	$32, R0, R1		// R1 = 32 - shift
	MOVW	R6>>R0, R6
	ORR	R7<<R1, R6, R6
shift_done:
	MOVW.P	4(R5), R1		// R1 = res[i]; resPtr++
	ADD	R1, R6
	MOVW.P	R6, 4(R4)		// out[i] = R6; outPtr++
	SUB.S	$1, R12
	BNE	outer
	RET
