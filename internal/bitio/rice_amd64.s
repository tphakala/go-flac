//go:build amd64

#include "textflag.h"

// TOPUP loads the next 8 bytes, tops the accumulator AX up to 56..63 valid bits (DX) and
// moves SI past the whole bytes that fit. The bits below the valid ones are then a preview
// of the next byte, which the next load puts in the same place again.
#define TOPUP(t) \
	MOVQ   (SI), t    \
	BSWAPQ t          \
	SHRXQ  DX, t, t   \
	ORQ    t, AX      \
	MOVQ   DX, t      \
	XORQ   $63, t     \
	SHRQ   $3, t      \
	ADDQ   t, SI      \
	ORQ    $56, DX

// SYMBOL takes one symbol of a group off AX. val gets its folded value plus 1<<k, because
// the stop bit stays in. DX loses only the zeros of the quotient: the k+1 bits behind them
// come off once for the whole group. AX moves on in two shifts, and the first does not wait
// for LZCNTQ, so the next symbol starts a cycle earlier than with a shift of val.
#define SYMBOL(val) \
	LZCNTQ AX, R13        \
	SHLXQ  R13, AX, val   \
	SHLXQ  R10, AX, AX    \
	SUBQ   R13, DX        \
	SHLXQ  R13, AX, AX    \
	SHRXQ  R11, val, val  \
	SHLXQ  CX, R13, R13   \
	ADDQ   R13, val

// PAIR takes two symbols off AX. The first goes to the low half of val, the second to the
// high half.
#define PAIR(val) \
	SYMBOL(val)    \
	SYMBOL(BX)     \
	SHLQ $32, BX   \
	ORQ  BX, val

// UNFOLD turns the values of four symbols, two in each of a and b with the first one in the
// low half, into residuals in X0. stops holds what SYMBOL left in every value.
#define UNFOLD(a, b, stops) \
	VMOVQ       a, X0         \
	VMOVQ       b, X1         \
	VPUNPCKLQDQ X1, X0, X0    \
	VPSUBD      stops, X0, X0 \
	VPSRLD      $1, X0, X1    \
	VPAND       X7, X0, X0    \
	VPSUBD      X0, X6, X0    \
	VPXOR       X1, X0, X0

// func readRice32AVX2(dst []int32, buf []byte, k uint, acc uint64, nbits uint) (n, pos int, accOut uint64, nbitsOut uint, high uint64)
//
// The comment of readRiceGo describes the contract and the groups.
//
// The values of a group are put together in two registers and unfolded as a vector. A group
// of 3 leaves the fourth lane 0 and stores all four, which is why it needs room for four.
//
// AX = accumulator, DX = its valid bits, CX = k, R10 = k+1, R11 = 63-k, SI = next byte,
// DI = end of dst, R8 = minus the symbols left, R15 = bits of a group without its zeros,
// X4 and X5 = 1<<k in three and in four lanes, X6 = 0, X7 = 1 in every lane. BX, R9, R12 and
// R13 are scratch.
TEXT ·readRice32AVX2(SB), NOSPLIT, $32-112
	MOVQ dst_base+0(FP), DI
	MOVQ dst_len+8(FP), R8
	LEAQ (DI)(R8*4), DI
	NEGQ R8
	MOVQ buf_base+24(FP), SI
	MOVQ buf_len+32(FP), R12
	LEAQ -8(SI)(R12*1), R12
	MOVQ R12, last-8(SP)             // last byte a load may start at; below 0 for a nil buf
	MOVQ k+48(FP), CX
	MOVQ acc+56(FP), AX
	MOVQ nbits+64(FP), DX
	LEAQ 1(CX), R10
	MOVQ $63, R11
	SUBQ CX, R11
	XORL R12, R12
	MOVQ R12, high-16(SP)
	VPCMPEQD X7, X7, X7
	VPSRLD $31, X7, X7
	VPXOR X6, X6, X6
	MOVL $1, R12
	SHLXL CX, R12, R12
	VMOVD R12, X5
	VPBROADCASTD X5, X5
	VPSRLDQ $4, X5, X4

next:
	CMPQ SI, last-8(SP)
	JGT  done
	CMPQ R8, $-4
	JGT  single
	CMPQ CX, $10
	JHI  three
	LEAQ (R10*4), R15

four:
	TOPUP(R13)
	MOVQ AX, acc-24(SP)
	MOVQ DX, nbits-32(SP)
	SUBQ R15, DX
	PAIR(R9)
	PAIR(R12)
	TESTQ DX, DX
	JLT  undo                        // the group took more bits than there were
	UNFOLD(R9, R12, X5)
	VMOVDQU X0, (DI)(R8*4)
	ADDQ $4, R8
	CMPQ SI, last-8(SP)
	JGT  done
	CMPQ R8, $-4
	JLE  four
	JMP  single

three:
	CMPQ CX, $15
	JHI  single
	LEAQ (R10)(R10*2), R15

threes:
	TOPUP(R13)
	MOVQ AX, acc-24(SP)
	MOVQ DX, nbits-32(SP)
	SUBQ R15, DX
	PAIR(R9)
	SYMBOL(R12)
	TESTQ DX, DX
	JLT  undo
	UNFOLD(R9, R12, X4)
	VMOVDQU X0, (DI)(R8*4)           // the fourth is 0 and overwritten by the next symbol
	ADDQ $3, R8
	CMPQ SI, last-8(SP)
	JGT  done
	CMPQ R8, $-4
	JLE  threes

single:
	TESTQ R8, R8
	JEQ  done
	TOPUP(R13)
	JMP  first

undo:
	MOVQ acc-24(SP), AX
	MOVQ nbits-32(SP), DX
first:
	LZCNTQ AX, R13
	LEAQ (R10)(R13*1), R15           // bits of the symbol
	CMPQ R15, DX
	JHI  done                        // longer than a topped-up accumulator
	JMP  decode
symbol:
	// With other code in front of it, this loop took 4.2 ns per symbol at k = 20 on an i5-7260U
	// instead of 2.8: its closing branch then crossed a 32-byte boundary.
	LZCNTQ AX, R13
	LEAQ (R10)(R13*1), R15
	CMPQ R15, DX
	JHI  next
decode:
	SUBQ  R15, DX
	SHLXQ R13, AX, R9                // the stop bit on top
	SHLXQ R15, AX, AX
	SHRXQ R11, R9, R9
	SHLXQ CX, R13, R13
	BZHIQ CX, R9, R9                 // remainder
	ORQ   R13, R9                    // folded value
	ORQ   R9, high-16(SP)
	SHRQ  $1, R9
	SBBL  R13, R13
	XORL  R13, R9
	MOVL  R9, (DI)(R8*4)
	INCQ  R8
	JNZ   symbol

done:
	ADDQ dst_len+8(FP), R8
	MOVQ R8, n+72(FP)
	SUBQ buf_base+24(FP), SI
	MOVQ SI, pos+80(FP)
	MOVQ AX, accOut+88(FP)
	MOVQ DX, nbitsOut+96(FP)
	MOVQ high-16(SP), R12
	MOVQ R12, high+104(FP)
	RET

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
