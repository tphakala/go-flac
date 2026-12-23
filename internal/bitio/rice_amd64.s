//go:build amd64

#include "textflag.h"

// APPEND adds the low len bits of code, at most 56, to the pending bits in AX and stores
// all whole bytes. DX counts the pending bits and is below 8 on entry and on exit. Bits of
// AX above them hold anything: the shift before the store drops them.
#define APPEND(code, len, t) \
	SHLXQ  len, AX, AX  \
	ORQ    code, AX     \
	ADDQ   len, DX      \
	MOVQ   DX, t        \
	NEGQ   t            \
	SHLXQ  t, AX, t     \
	BSWAPQ t            \
	MOVQ   t, (DI)      \
	MOVQ   DX, t        \
	SHRQ   $3, t        \
	ADDQ   t, DI        \
	ANDL   $7, DX

// func writeRice32AVX2(res []int32, buf []byte, k uint, pend uint64, npend uint) (n, pos int, pendOut uint64, npendOut uint)
//
// The comment of writeRiceBlocks describes the contract and the steps.
//
// SI = next residual, R8 = last start of a block, DI = next byte, R9 = last start with room
// for a block, AX = pending bits, DX = their count. Y10..Y15 are constants.
TEXT ·writeRice32AVX2(SB), NOSPLIT, $0-104
	MOVQ res_base+0(FP), SI
	MOVQ res_len+8(FP), R8
	LEAQ -32(SI)(R8*4), R8
	MOVQ buf_base+24(FP), DI
	MOVQ buf_len+32(FP), R9
	LEAQ -32(DI)(R9*1), R9           // four stores of 8 bytes, each at most 7 after the last
	MOVQ k+48(FP), CX
	MOVQ pend+56(FP), AX
	MOVQ npend+64(FP), DX

	VMOVQ CX, X15                    // k, a shift count
	LEAQ 1(CX), R10
	VMOVD R10, X14
	VPBROADCASTD X14, Y14            // k+1
	MOVL $1, R10
	SHLXL CX, R10, R10
	VMOVD R10, X12
	VPBROADCASTD X12, Y12            // 1<<k, the stop bit
	DECL R10
	VMOVD R10, X13
	VPBROADCASTD X13, Y13            // (1<<k)-1
	VPCMPEQD Y11, Y11, Y11
	VPSRLQ $32, Y11, Y11             // low dword of every 64-bit lane
	MOVL $64, R10
	VMOVD R10, X10
	VPBROADCASTD X10, Y10

block:
	CMPQ SI, R8
	JGT  done
	CMPQ DI, R9
	JGT  done
	VMOVDQU (SI), Y0
	VPADDD  Y0, Y0, Y1
	VPSRAD  $31, Y0, Y0
	VPXOR   Y1, Y0, Y0               // zigzag
	VPSRLD  X15, Y0, Y1
	VPMINUD Y10, Y1, Y1              // quotient; from 64 on a code is too long either way,
	                                 // and the clamp keeps the lengths below from wrapping
	VPAND   Y13, Y0, Y0
	VPOR    Y12, Y0, Y0              // code
	VPADDD  Y14, Y1, Y1              // length

	VPSRLQ  $32, Y1, Y3              // lengths and codes of the odd lanes
	VPSRLQ  $32, Y0, Y4
	VPAND   Y11, Y0, Y0
	VPSLLVQ Y3, Y0, Y0
	VPOR    Y4, Y0, Y0               // four pairs
	VPADDD  Y3, Y1, Y1
	VPAND   Y11, Y1, Y1              // and their lengths

	CMPQ k+48(FP), $11               // above that, four codes rarely fit 56 bits
	JHI  pairs

	VPUNPCKHQDQ Y0, Y0, Y2
	VPUNPCKHQDQ Y1, Y1, Y3
	VPSLLVQ Y3, Y0, Y4
	VPOR    Y2, Y4, Y4               // two groups of four, in the low half of each lane
	VPADDQ  Y3, Y1, Y5
	VMOVQ   X4, R10
	VMOVQ   X5, R11
	VEXTRACTI128 $1, Y4, X4
	VEXTRACTI128 $1, Y5, X5
	VMOVQ   X4, R12
	VMOVQ   X5, R13
	CMPQ R11, $56
	JHI  pairs
	CMPQ R13, $56
	JHI  pairs
	APPEND(R10, R11, BX)
	APPEND(R12, R13, BX)
	ADDQ $32, SI
	JMP  block

pairs:
	VMOVQ   X0, R10
	VMOVQ   X1, R11
	VPEXTRQ $1, X0, R12
	VPEXTRQ $1, X1, R13
	VEXTRACTI128 $1, Y0, X0
	VEXTRACTI128 $1, Y1, X1
	VMOVQ   X1, BX
	VPEXTRQ $1, X1, CX
	CMPQ R11, $56
	JHI  done
	CMPQ R13, $56
	JHI  done
	CMPQ BX, $56
	JHI  done
	CMPQ CX, $56
	JHI  done
	APPEND(R10, R11, R15)
	APPEND(R12, R13, R15)
	VMOVQ   X0, R10
	VPEXTRQ $1, X0, R12
	APPEND(R10, BX, R15)
	APPEND(R12, CX, R15)
	ADDQ $32, SI
	JMP  block

done:
	SUBQ res_base+0(FP), SI
	SHRQ $2, SI
	MOVQ SI, n+72(FP)
	SUBQ buf_base+24(FP), DI
	MOVQ DI, pos+80(FP)
	MOVQ AX, pendOut+88(FP)
	MOVQ DX, npendOut+96(FP)
	VZEROUPPER
	RET
