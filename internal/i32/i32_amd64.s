//go:build amd64

#include "textflag.h"

// int32 (de)interleave on AMD64.
//
// Interleaving is pure 32-bit-lane data movement: no arithmetic happens, so the
// bit pattern of each lane is irrelevant and the AVX1 floating-point shuffles
// (VUNPCKLPS / VUNPCKHPS / VPERM2F128 / VSHUFPS / VUNPCKLPD / VUNPCKHPD) move
// int32 lanes exactly as they move float32 lanes. The chain is load -> shuffle
// -> store with no integer ALU op in between, so there is no FP/integer
// domain-crossing penalty. The scalar tails use the integer MOVL instead of the
// f32 VMOVSS. These kernels are the int32 counterparts of interleave2AVX /
// deinterleave2AVX in ../f32/f32_amd64.s and require only AVX (not AVX2).

// func interleave2AVX(dst, a, b []int32)
// Interleaves two slices: dst[0]=a[0], dst[1]=b[0], dst[2]=a[1], dst[3]=b[1], ...
TEXT ·interleave2AVX(SB), NOSPLIT, $0-72
    MOVQ dst_base+0(FP), DX    // dst pointer
    MOVQ a_base+24(FP), SI     // a pointer
    MOVQ a_len+32(FP), CX      // n = len(a)
    MOVQ b_base+48(FP), DI     // b pointer

    // Process 8 pairs at a time (16 output elements)
    MOVQ CX, AX
    SHRQ $3, AX                // AX = n / 8
    JZ   interleave2_avx_remainder

interleave2_avx_loop8:
    VMOVUPS (SI), Y0           // Y0 = [a0..a7]
    VMOVUPS (DI), Y1           // Y1 = [b0..b7]

    // Unpack within 128-bit lanes
    VUNPCKLPS Y1, Y0, Y2       // [a0,b0,a1,b1 | a4,b4,a5,b5]
    VUNPCKHPS Y1, Y0, Y3       // [a2,b2,a3,b3 | a6,b6,a7,b7]

    // Permute to get final order
    VPERM2F128 $0x20, Y3, Y2, Y4  // [a0,b0,a1,b1,a2,b2,a3,b3]
    VPERM2F128 $0x31, Y3, Y2, Y5  // [a4,b4,a5,b5,a6,b6,a7,b7]

    VMOVUPS Y4, (DX)
    VMOVUPS Y5, 32(DX)

    ADDQ $32, SI               // a += 8 * 4
    ADDQ $32, DI               // b += 8 * 4
    ADDQ $64, DX               // dst += 16 * 4
    DECQ AX
    JNZ  interleave2_avx_loop8

interleave2_avx_remainder:
    ANDQ $7, CX
    JZ   interleave2_avx_done

interleave2_avx_scalar:
    MOVL (SI), AX
    MOVL (DI), BX
    MOVL AX, (DX)
    MOVL BX, 4(DX)
    ADDQ $4, SI
    ADDQ $4, DI
    ADDQ $8, DX
    DECQ CX
    JNZ  interleave2_avx_scalar

interleave2_avx_done:
    VZEROUPPER
    RET

// func deinterleave2AVX(a, b, src []int32)
// Deinterleaves: a[0]=src[0], b[0]=src[1], a[1]=src[2], b[1]=src[3], ...
// 1. VSHUFPS $0x88 gathers the evens (a's), $0xDD gathers the odds (b's)
// 2. VPERM2F128 + VUNPCKLPD/VUNPCKHPD reorder the 64-bit chunks across lanes
TEXT ·deinterleave2AVX(SB), NOSPLIT, $0-72
    MOVQ a_base+0(FP), DX      // a pointer
    MOVQ a_len+8(FP), CX       // n = len(a)
    MOVQ b_base+24(FP), R8     // b pointer
    MOVQ src_base+48(FP), SI   // src pointer

    // Process 8 pairs at a time
    MOVQ CX, AX
    SHRQ $3, AX
    JZ   deinterleave2_avx_remainder

deinterleave2_avx_loop8:
    VMOVUPS (SI), Y0           // [a0,b0,a1,b1 | a2,b2,a3,b3]
    VMOVUPS 32(SI), Y1         // [a4,b4,a5,b5 | a6,b6,a7,b7]

    // Gather evens / odds within each 128-bit lane
    VSHUFPS $0x88, Y1, Y0, Y2  // [a0,a1,a4,a5 | a2,a3,a6,a7]
    VSHUFPS $0xDD, Y1, Y0, Y3  // [b0,b1,b4,b5 | b2,b3,b6,b7]

    // Reorder Y2 -> [a0,a1,a2,a3 | a4,a5,a6,a7]
    VPERM2F128 $0x01, Y2, Y2, Y4  // [a2,a3,a6,a7 | a0,a1,a4,a5]
    VUNPCKLPD Y4, Y2, Y5
    VUNPCKHPD Y4, Y2, Y6
    VPERM2F128 $0x20, Y6, Y5, Y7  // a's in order

    // Reorder Y3 -> [b0,b1,b2,b3 | b4,b5,b6,b7]
    VPERM2F128 $0x01, Y3, Y3, Y4
    VUNPCKLPD Y4, Y3, Y5
    VUNPCKHPD Y4, Y3, Y6
    VPERM2F128 $0x20, Y6, Y5, Y4  // b's in order

    VMOVUPS Y7, (DX)           // store a
    VMOVUPS Y4, (R8)           // store b

    ADDQ $64, SI               // src += 16 * 4
    ADDQ $32, DX               // a += 8 * 4
    ADDQ $32, R8               // b += 8 * 4
    DECQ AX
    JNZ  deinterleave2_avx_loop8

deinterleave2_avx_remainder:
    ANDQ $7, CX
    JZ   deinterleave2_avx_done

deinterleave2_avx_scalar:
    MOVL (SI), AX
    MOVL 4(SI), BX
    MOVL AX, (DX)
    MOVL BX, (R8)
    ADDQ $8, SI
    ADDQ $4, DX
    ADDQ $4, R8
    DECQ CX
    JNZ  deinterleave2_avx_scalar

deinterleave2_avx_done:
    VZEROUPPER
    RET

// Arithmetic, decorrelation and fixed-predictor kernels.
//
// Unlike the (de)interleave kernels above (pure 32-bit-lane data movement on
// AVX1 float shuffles), these do integer ALU work on 256-bit lanes, which
// requires AVX2 (VPADDD/VPSUBD/VPSRAD/VPSLLD/VPAND/VPOR). They are dispatched
// from i32_amd64.go gated on the AVX2 CPU feature, with the pure-Go reference as
// the fallback. Each processes 8 int32 (one YMM) per iteration with a scalar
// tail. The Go assembler's 3-operand order is dst-last: VPSUBD a, b, c is
// c = b - a.

// func addAVX2(dst, a, b []int32)
TEXT ·addAVX2(SB), NOSPLIT, $0-72
    MOVQ dst_base+0(FP), DX
    MOVQ dst_len+8(FP), CX
    MOVQ a_base+24(FP), SI
    MOVQ b_base+48(FP), DI

    MOVQ CX, AX
    SHRQ $3, AX
    JZ   add_remainder

add_loop8:
    VMOVDQU (SI), Y0
    VMOVDQU (DI), Y1
    VPADDD  Y1, Y0, Y2         // Y2 = a + b
    VMOVDQU Y2, (DX)
    ADDQ $32, SI
    ADDQ $32, DI
    ADDQ $32, DX
    DECQ AX
    JNZ  add_loop8

add_remainder:
    ANDQ $7, CX
    JZ   add_done

add_scalar:
    MOVL (SI), AX
    ADDL (DI), AX
    MOVL AX, (DX)
    ADDQ $4, SI
    ADDQ $4, DI
    ADDQ $4, DX
    DECQ CX
    JNZ  add_scalar

add_done:
    VZEROUPPER
    RET

// func subAVX2(dst, a, b []int32)
TEXT ·subAVX2(SB), NOSPLIT, $0-72
    MOVQ dst_base+0(FP), DX
    MOVQ dst_len+8(FP), CX
    MOVQ a_base+24(FP), SI
    MOVQ b_base+48(FP), DI

    MOVQ CX, AX
    SHRQ $3, AX
    JZ   sub_remainder

sub_loop8:
    VMOVDQU (SI), Y0
    VMOVDQU (DI), Y1
    VPSUBD  Y1, Y0, Y2         // Y2 = a - b
    VMOVDQU Y2, (DX)
    ADDQ $32, SI
    ADDQ $32, DI
    ADDQ $32, DX
    DECQ AX
    JNZ  sub_loop8

sub_remainder:
    ANDQ $7, CX
    JZ   sub_done

sub_scalar:
    MOVL (SI), AX
    SUBL (DI), AX
    MOVL AX, (DX)
    ADDQ $4, SI
    ADDQ $4, DI
    ADDQ $4, DX
    DECQ CX
    JNZ  sub_scalar

sub_done:
    VZEROUPPER
    RET

// func midSideEncodeAVX2(mid, side, left, right []int32)
// mid = (left + right) >> 1 (arithmetic), side = left - right
TEXT ·midSideEncodeAVX2(SB), NOSPLIT, $0-96
    MOVQ mid_base+0(FP), DX
    MOVQ mid_len+8(FP), CX
    MOVQ side_base+24(FP), R8
    MOVQ left_base+48(FP), SI
    MOVQ right_base+72(FP), DI

    MOVQ CX, AX
    SHRQ $3, AX
    JZ   mse_remainder

mse_loop8:
    VMOVDQU (SI), Y0           // left
    VMOVDQU (DI), Y1           // right
    VPADDD  Y1, Y0, Y2         // left + right
    VPSRAD  $1, Y2, Y2         // (left + right) >> 1
    VMOVDQU Y2, (DX)           // mid
    VPSUBD  Y1, Y0, Y3         // left - right
    VMOVDQU Y3, (R8)           // side
    ADDQ $32, SI
    ADDQ $32, DI
    ADDQ $32, DX
    ADDQ $32, R8
    DECQ AX
    JNZ  mse_loop8

mse_remainder:
    ANDQ $7, CX
    JZ   mse_done

mse_scalar:
    MOVL (SI), AX              // left
    MOVL (DI), BX              // right
    MOVL AX, R9
    ADDL BX, R9                // left + right
    SARL $1, R9                // >> 1 arithmetic
    MOVL R9, (DX)              // mid
    SUBL BX, AX                // left - right
    MOVL AX, (R8)              // side
    ADDQ $4, SI
    ADDQ $4, DI
    ADDQ $4, DX
    ADDQ $4, R8
    DECQ CX
    JNZ  mse_scalar

mse_done:
    VZEROUPPER
    RET

// func midSideDecodeAVX2(left, right, mid, side []int32)
// sum = (mid<<1)|(side&1); left = (sum+side)>>1; right = (sum-side)>>1
TEXT ·midSideDecodeAVX2(SB), NOSPLIT, $0-96
    MOVQ left_base+0(FP), DX
    MOVQ left_len+8(FP), CX
    MOVQ right_base+24(FP), R8
    MOVQ mid_base+48(FP), SI
    MOVQ side_base+72(FP), DI

    MOVQ CX, AX
    SHRQ $3, AX
    JZ   msd_remainder

    VPCMPEQD Y4, Y4, Y4        // all ones
    VPSRLD   $31, Y4, Y4       // each lane = 1 (the parity mask)

msd_loop8:
    VMOVDQU (SI), Y0           // mid
    VMOVDQU (DI), Y1           // side
    VPSLLD  $1, Y0, Y2         // mid << 1
    VPAND   Y4, Y1, Y3         // side & 1
    VPOR    Y3, Y2, Y2         // sum = (mid<<1)|(side&1)
    VPADDD  Y1, Y2, Y5         // sum + side
    VPSRAD  $1, Y5, Y5         // left
    VMOVDQU Y5, (DX)
    VPSUBD  Y1, Y2, Y6         // sum - side
    VPSRAD  $1, Y6, Y6         // right
    VMOVDQU Y6, (R8)
    ADDQ $32, SI
    ADDQ $32, DI
    ADDQ $32, DX
    ADDQ $32, R8
    DECQ AX
    JNZ  msd_loop8

msd_remainder:
    ANDQ $7, CX
    JZ   msd_done

msd_scalar:
    MOVL (SI), AX              // mid
    MOVL (DI), BX              // side
    MOVL AX, R9
    SHLL $1, R9                // mid << 1
    MOVL BX, R10
    ANDL $1, R10               // side & 1
    ORL  R10, R9               // sum
    MOVL R9, AX
    ADDL BX, AX
    SARL $1, AX                // (sum+side)>>1
    MOVL AX, (DX)              // left
    MOVL R9, AX
    SUBL BX, AX
    SARL $1, AX                // (sum-side)>>1
    MOVL AX, (R8)              // right
    ADDQ $4, SI
    ADDQ $4, DI
    ADDQ $4, DX
    ADDQ $4, R8
    DECQ CX
    JNZ  msd_scalar

msd_done:
    VZEROUPPER
    RET

// func diff1AVX2(dst, src []int32)
// dst[0]=src[0]; dst[n]=src[n]-src[n-1]
TEXT ·diff1AVX2(SB), NOSPLIT, $0-48
    MOVQ dst_base+0(FP), DX
    MOVQ src_base+24(FP), SI
    MOVQ src_len+32(FP), CX

    MOVL (SI), AX
    MOVL AX, (DX)              // warm-up dst[0]=src[0]
    DECQ CX                    // residual count = len-1
    JZ   diff1_done
    ADDQ $4, DX                // &dst[1]

    MOVQ CX, AX
    SHRQ $3, AX
    JZ   diff1_remainder

diff1_loop8:
    VMOVDQU 4(SI), Y0          // src[n]
    VMOVDQU (SI), Y1           // src[n-1]
    VPSUBD  Y1, Y0, Y2         // src[n] - src[n-1]
    VMOVDQU Y2, (DX)
    ADDQ $32, SI
    ADDQ $32, DX
    DECQ AX
    JNZ  diff1_loop8

diff1_remainder:
    ANDQ $7, CX
    JZ   diff1_done

diff1_scalar:
    MOVL 4(SI), AX
    SUBL (SI), AX
    MOVL AX, (DX)
    ADDQ $4, SI
    ADDQ $4, DX
    DECQ CX
    JNZ  diff1_scalar

diff1_done:
    VZEROUPPER
    RET

// func diff2AVX2(dst, src []int32)
// dst[0:2]=src[0:2]; dst[n]=src[n]-2*src[n-1]+src[n-2] = (v0+v2)-2*v1
TEXT ·diff2AVX2(SB), NOSPLIT, $0-48
    MOVQ dst_base+0(FP), DX
    MOVQ src_base+24(FP), SI
    MOVQ src_len+32(FP), CX

    MOVL (SI), AX
    MOVL AX, (DX)
    MOVL 4(SI), AX
    MOVL AX, 4(DX)             // warm-up dst[0:2]=src[0:2]
    SUBQ $2, CX                // residual count = len-2
    ADDQ $8, DX                // &dst[2]

    MOVQ CX, AX
    SHRQ $3, AX
    JZ   diff2_remainder

diff2_loop8:
    VMOVDQU 8(SI), Y0          // v0 = src[n]
    VMOVDQU (SI), Y2           // v2 = src[n-2]
    VPADDD  Y2, Y0, Y0         // v0 + v2
    VMOVDQU 4(SI), Y1          // v1 = src[n-1]
    VPSLLD  $1, Y1, Y1         // 2*v1
    VPSUBD  Y1, Y0, Y0         // (v0+v2) - 2*v1
    VMOVDQU Y0, (DX)
    ADDQ $32, SI
    ADDQ $32, DX
    DECQ AX
    JNZ  diff2_loop8

diff2_remainder:
    ANDQ $7, CX
    JZ   diff2_done

diff2_scalar:
    MOVL 8(SI), AX             // v0
    MOVL 4(SI), BX             // v1
    SHLL $1, BX                // 2*v1
    SUBL BX, AX                // v0 - 2*v1
    ADDL (SI), AX              // + v2
    MOVL AX, (DX)
    ADDQ $4, SI
    ADDQ $4, DX
    DECQ CX
    JNZ  diff2_scalar

diff2_done:
    VZEROUPPER
    RET

// func diff3AVX2(dst, src []int32)
// dst[0:3]=src[0:3]; dst[n]=src[n]-3src[n-1]+3src[n-2]-src[n-3] = (v0-v3)-3*(v1-v2)
TEXT ·diff3AVX2(SB), NOSPLIT, $0-48
    MOVQ dst_base+0(FP), DX
    MOVQ src_base+24(FP), SI
    MOVQ src_len+32(FP), CX

    MOVL (SI), AX
    MOVL AX, (DX)
    MOVL 4(SI), AX
    MOVL AX, 4(DX)
    MOVL 8(SI), AX
    MOVL AX, 8(DX)             // warm-up dst[0:3]=src[0:3]
    SUBQ $3, CX                // residual count = len-3
    ADDQ $12, DX               // &dst[3]

    MOVQ CX, AX
    SHRQ $3, AX
    JZ   diff3_remainder

diff3_loop8:
    VMOVDQU 12(SI), Y0         // v0 = src[n]
    VMOVDQU (SI), Y3           // v3 = src[n-3]
    VPSUBD  Y3, Y0, Y0         // a = v0 - v3
    VMOVDQU 8(SI), Y1          // v1 = src[n-1]
    VMOVDQU 4(SI), Y2          // v2 = src[n-2]
    VPSUBD  Y2, Y1, Y1         // b = v1 - v2
    VPSLLD  $1, Y1, Y4         // 2*b
    VPADDD  Y1, Y4, Y4         // 3*b
    VPSUBD  Y4, Y0, Y0         // a - 3*b
    VMOVDQU Y0, (DX)
    ADDQ $32, SI
    ADDQ $32, DX
    DECQ AX
    JNZ  diff3_loop8

diff3_remainder:
    ANDQ $7, CX
    JZ   diff3_done

diff3_scalar:
    MOVL 12(SI), AX            // v0
    SUBL (SI), AX              // v0 - v3
    MOVL 8(SI), BX             // v1
    SUBL 4(SI), BX             // b = v1 - v2
    MOVL BX, R9
    SHLL $1, R9                // 2*b
    ADDL R9, BX                // 3*b
    SUBL BX, AX                // (v0-v3) - 3*b
    MOVL AX, (DX)
    ADDQ $4, SI
    ADDQ $4, DX
    DECQ CX
    JNZ  diff3_scalar

diff3_done:
    VZEROUPPER
    RET

// func diff4AVX2(dst, src []int32)
// dst[0:4]=src[0:4]; dst[n]=src[n]-4src[n-1]+6src[n-2]-4src[n-3]+src[n-4]
//                          = (v0+v4) - 4*(v1+v3) + 6*v2
TEXT ·diff4AVX2(SB), NOSPLIT, $0-48
    MOVQ dst_base+0(FP), DX
    MOVQ src_base+24(FP), SI
    MOVQ src_len+32(FP), CX

    MOVL (SI), AX
    MOVL AX, (DX)
    MOVL 4(SI), AX
    MOVL AX, 4(DX)
    MOVL 8(SI), AX
    MOVL AX, 8(DX)
    MOVL 12(SI), AX
    MOVL AX, 12(DX)            // warm-up dst[0:4]=src[0:4]
    SUBQ $4, CX                // residual count = len-4
    ADDQ $16, DX               // &dst[4]

    MOVQ CX, AX
    SHRQ $3, AX
    JZ   diff4_remainder

diff4_loop8:
    VMOVDQU 16(SI), Y0         // v0 = src[n]
    VMOVDQU (SI), Y1           // v4 = src[n-4]
    VPADDD  Y1, Y0, Y0         // s04 = v0 + v4
    VMOVDQU 12(SI), Y1         // v1 = src[n-1]
    VMOVDQU 4(SI), Y2          // v3 = src[n-3]
    VPADDD  Y2, Y1, Y1         // s13 = v1 + v3
    VPSLLD  $2, Y1, Y1         // 4*s13
    VPSUBD  Y1, Y0, Y0         // s04 - 4*s13
    VMOVDQU 8(SI), Y2          // v2 = src[n-2]
    VPSLLD  $2, Y2, Y3         // 4*v2
    VPSLLD  $1, Y2, Y2         // 2*v2
    VPADDD  Y2, Y3, Y3         // 6*v2
    VPADDD  Y3, Y0, Y0         // + 6*v2
    VMOVDQU Y0, (DX)
    ADDQ $32, SI
    ADDQ $32, DX
    DECQ AX
    JNZ  diff4_loop8

diff4_remainder:
    ANDQ $7, CX
    JZ   diff4_done

diff4_scalar:
    MOVL 16(SI), AX            // v0
    ADDL (SI), AX              // v0 + v4
    MOVL 12(SI), BX            // v1
    ADDL 4(SI), BX             // v1 + v3
    SHLL $2, BX                // 4*(v1+v3)
    SUBL BX, AX                // s04 - 4*s13
    MOVL 8(SI), BX             // v2
    MOVL BX, R9
    SHLL $2, R9                // 4*v2
    SHLL $1, BX                // 2*v2
    ADDL R9, BX                // 6*v2
    ADDL BX, AX                // + 6*v2
    MOVL AX, (DX)
    ADDQ $4, SI
    ADDQ $4, DX
    DECQ CX
    JNZ  diff4_scalar

diff4_done:
    VZEROUPPER
    RET

// func cumsumAVX2(a []int32)
// In-place inclusive prefix sum: a[i] += a[i-1] for i in 1..n-1 (a[0] kept).
// This is the order-1 fixed-predictor restore and the building block the
// Restore1..Restore4 wrappers compose. Each 256-bit block computes a standalone
// 8-element inclusive prefix sum (two within-128 shift-adds plus one cross-128
// carry), adds the running total of all earlier blocks, then broadcasts its own
// last lane as the running total for the next block. The scalar tail reads the
// previous cumulative value straight from memory, so it needs no vector carry.
TEXT ·cumsumAVX2(SB), NOSPLIT, $0-24
    MOVQ a_base+0(FP), DX
    MOVQ a_len+8(FP), CX

    MOVQ CX, AX
    SHRQ $3, AX                // AX = n / 8 (block count; >=1, dispatch gates n>=8)
    JZ   cumsum_remainder

    VPXOR Y3, Y3, Y3           // Y3 = running carry (total of earlier blocks) = 0

cumsum_loop8:
    VMOVDQU (DX), Y0           // block [x0..x7]
    VPSLLDQ $4, Y0, Y1         // shift each 128-bit half left 1 lane (zero fill)
    VPADDD  Y1, Y0, Y0         // partial within-128 prefix
    VPSLLDQ $8, Y0, Y1         // shift each 128-bit half left 2 lanes
    VPADDD  Y1, Y0, Y0         // low/high halves each hold a 4-elem prefix sum
    VPSHUFD $0xFF, Y0, Y2      // broadcast lane 3 of each half: low=[L3..], high=[H3..]
    VPERM2I128 $0x08, Y2, Y2, Y2 // low half -> 0, high half -> [L3,L3,L3,L3]
    VPADDD  Y2, Y0, Y0         // fold low-half total into high half: full 8-elem prefix
    VPADDD  Y3, Y0, Y0         // add carry accumulated from earlier blocks
    VMOVDQU Y0, (DX)
    VPSHUFD $0xFF, Y0, Y2      // high half = [lane7 x4]
    VPERM2I128 $0x11, Y2, Y2, Y3 // Y3 = [lane7 x8] = new running total
    ADDQ $32, DX
    DECQ AX
    JNZ  cumsum_loop8

cumsum_remainder:
    ANDQ $7, CX
    JZ   cumsum_done

    MOVL -4(DX), BX            // carry = previous cumulative value (a[i-1] in memory)

cumsum_scalar:
    MOVL (DX), AX
    ADDL BX, AX
    MOVL AX, (DX)
    MOVL AX, BX
    ADDQ $4, DX
    DECQ CX
    JNZ  cumsum_scalar

cumsum_done:
    VZEROUPPER
    RET

// func lpcResidualEncodeAVX2(res, samples, coeffs []int32, shift uint)
// Quantized-LPC encode FIR, vectorized across 8 output samples per iteration:
//
//	res[i] = samples[i] - int32((Σ_j coeffs[j]*samples[i-1-j]) >> shift)
//
// For each tap j the 8-sample window samples[i-1-j..i+6-j] is widened to int64
// (VPMULDQ on the even int32 lanes, then again on the odd lanes shifted into
// place) and multiply-accumulated into two int64x4 accumulators: Y0 holds output
// lanes {0,2,4,6}, Y1 holds {1,3,5,7}. After the tap loop each accumulator is
// arithmetic-shifted right by shift, then the low 32 bits are recombined into the
// int32x8 prediction and subtracted from samples[i..i+7].
//
// AVX2 has no 64-bit arithmetic shift, so it is emulated as
// asr(x,s) = ((x XOR 2^63) >>u s) - 2^(63-s), with VPSRLVQ supplying the logical
// shift by the broadcast count. The first 'order' samples are the verbatim
// warm-up; the (n-order) mod 8 trailing outputs use a scalar int64 recurrence.
// The dispatch guarantees order >= 1 and n-order >= 8 (at least one full block).
TEXT ·lpcResidualEncodeAVX2(SB), NOSPLIT, $0-80
    MOVQ res_base+0(FP), DI
    MOVQ res_len+8(FP), DX          // n
    MOVQ samples_base+24(FP), SI
    MOVQ coeffs_base+48(FP), R9
    MOVQ coeffs_len+56(FP), R10      // order

    // warm-up: res[0:order] = samples[0:order]
    XORQ AX, AX
lpcenc_warmup:
    MOVL (SI)(AX*4), CX
    MOVL CX, (DI)(AX*4)
    INCQ AX
    CMPQ AX, R10
    JL   lpcenc_warmup

    LEAQ -4(SI)(R10*4), BX           // winBase = &samples[order-1]
    LEAQ (DI)(R10*4), DI             // DI = &res[order]
    SUBQ R10, DX                     // residual count = n - order
    MOVQ DX, R12
    SHRQ $3, R12                     // R12 = full 8-blocks (>=1)
    ANDQ $7, DX
    MOVQ DX, R13                     // R13 = remaining tail outputs

    // Build the shift constants once. Y8 = broadcast count; Y9 = 2^(63-s)
    // offset; Y7 = 2^63 bias; Y6 = low-32 mask 0x00000000FFFFFFFF.
    VPCMPEQD Y10, Y10, Y10           // all ones
    VPSLLQ   $63, Y10, Y7            // bias = 0x8000000000000000 per qword
    VPSRLQ   $32, Y10, Y6            // mask = 0x00000000FFFFFFFF per qword
    MOVQ shift+72(FP), AX
    VMOVQ AX, X8
    VPBROADCASTQ X8, Y8              // count vector (shift per qword)
    MOVQ $63, CX
    SUBQ AX, CX                      // CX = 63 - shift
    MOVQ $1, AX
    SHLQ CX, AX                      // AX = 1 << (63 - shift)
    VMOVQ AX, X9
    VPBROADCASTQ X9, Y9              // offset vector

lpcenc_block:
    VPXOR Y0, Y0, Y0                 // acc_even = 0
    VPXOR Y1, Y1, Y1                 // acc_odd  = 0
    XORQ R11, R11                    // j = 0
    MOVQ BX, AX                      // window ptr = winBase - j*4
lpcenc_tap:
    VMOVDQU (AX), Y2                 // S = samples[i-1-j .. i+6-j]
    VPBROADCASTD (R9)(R11*4), Y3     // C = coeffs[j] in all lanes
    VPMULDQ Y3, Y2, Y5               // Peven = S_even * C  (int64x4, lanes 0,2,4,6)
    VPSRLQ  $32, Y2, Y4              // bring odd int32 lanes into the low halves
    VPMULDQ Y3, Y4, Y4               // Podd  = S_odd  * C  (int64x4, lanes 1,3,5,7)
    VPADDQ  Y5, Y0, Y0               // acc_even += Peven
    VPADDQ  Y4, Y1, Y1               // acc_odd  += Podd
    SUBQ $4, AX                      // window for tap j+1 starts one sample earlier
    INCQ R11
    CMPQ R11, R10
    JL   lpcenc_tap

    // acc_even: arithmetic shift right by shift, then keep low 32 of each qword.
    VPXOR   Y7, Y0, Y0               // x XOR bias
    VPSRLVQ Y8, Y0, Y0               // >>u shift (per lane)
    VPSUBQ  Y9, Y0, Y0               // - 2^(63-shift)  => arithmetic shift result
    VPAND   Y6, Y0, Y0               // keep low 32 (even predictions at lanes 0,2,4,6)
    // acc_odd: same shift, then move low 32 into the high half of each qword.
    VPXOR   Y7, Y1, Y1
    VPSRLVQ Y8, Y1, Y1
    VPSUBQ  Y9, Y1, Y1
    VPSLLQ  $32, Y1, Y1              // odd predictions at lanes 1,3,5,7
    VPOR    Y1, Y0, Y0               // pred = int32x8 [p0..p7]
    VMOVDQU 4(BX), Y2                // samples[i..i+7]
    VPSUBD  Y0, Y2, Y2               // res = samples - pred
    VMOVDQU Y2, (DI)

    ADDQ $32, BX
    ADDQ $32, DI
    DECQ R12
    JNZ  lpcenc_block

    TESTQ R13, R13
    JZ    lpcenc_done
    MOVQ shift+72(FP), CX            // CL = shift for the scalar SARQ
lpcenc_tail_out:
    XORQ R8, R8                      // acc = 0 (int64)
    XORQ R11, R11                    // j = 0
    MOVQ BX, AX                      // window ptr
lpcenc_tail_tap:
    MOVLQSX (AX), DX                 // sign-extend samples[i-1-j]
    MOVLQSX (R9)(R11*4), SI          // sign-extend coeffs[j] (SI is free after warm-up)
    IMULQ   SI, DX
    ADDQ    DX, R8                   // acc += coeffs[j]*samples[i-1-j]
    SUBQ    $4, AX
    INCQ    R11
    CMPQ    R11, R10
    JL      lpcenc_tail_tap
    MOVQ R8, AX
    SARQ CX, AX                      // pred = acc >> shift (arithmetic)
    MOVL 4(BX), DX                   // samples[i]
    SUBL AX, DX                      // - pred (low 32)
    MOVL DX, (DI)
    ADDQ $4, BX
    ADDQ $4, DI
    DECQ R13
    JNZ  lpcenc_tail_out

lpcenc_done:
    VZEROUPPER
    RET

// func lpcRestoreAVX2(out, residual *int32, n int, coeffs *[restoreScalarTaps]int64, rcoeffs *[maxLPCRestoreOrder]int32, groups int, shift uint)
// Quantized-LPC decode recurrence:
//
//	out[i] = residual[i] + int32((sum of coeffs[j]*out[i-1-j]) >> shift)
//
// One sample per iteration, see lpc_restore_simd.go. out and residual point at
// the first sample to restore, n >= 1 is the number of samples, and the
// 4 + 8*groups samples before out are already restored. coeffs holds the four
// newest taps. rcoeffs holds the older ones in groups of 8, newest group first and
// oldest tap first within a group, which is the order a load of 8 samples has.
// groups is 1..4. lpcRestoreSIMD sets all of this up.
//
// Two of the four newest samples live in registers. The other two are reloaded,
// which forwards from the store buffer: a 4-byte load matches the 4-byte store it
// reads (see restoreScalarTaps for the wide loads that do not).
//
// VPMULDQ multiplies the even int32 lanes, so the odd lanes of the samples and of
// the coefficients are shifted down for a second one. The shift is a SARXQ (BMI2):
// SARQ by CL is slower on Intel cores and sits on the serial path.
//
// DI = out, SI = residual - out, R8 = end of out, CX = shift, DX = groups,
// R9..R12 = coeffs[0..3], R13 = out[i-1], R15 = out[i-2], Y8..Y15 = rcoeffs, even
// lanes then odd lanes per group. R14 is the goroutine register and stays untouched.
TEXT ·lpcRestoreAVX2(SB), NOSPLIT, $0-56
    MOVQ out+0(FP), DI
    MOVQ residual+8(FP), SI
    MOVQ n+16(FP), R8
    MOVQ coeffs+24(FP), AX
    MOVQ rcoeffs+32(FP), BX
    MOVQ groups+40(FP), DX
    MOVQ shift+48(FP), CX
    LEAQ (DI)(R8*4), R8              // R8 = &out[n] (end sentinel)
    SUBQ DI, SI                      // residual[i] is now (SI)(DI*1)

    MOVQ 0(AX), R9
    MOVQ 8(AX), R10
    MOVQ 16(AX), R11
    MOVQ 24(AX), R12
    VMOVDQU 0(BX), Y8                // group 1: taps 4..11
    VPSRLQ  $32, Y8, Y9
    VMOVDQU 32(BX), Y10              // group 2: taps 12..19
    VPSRLQ  $32, Y10, Y11
    VMOVDQU 64(BX), Y12              // group 3: taps 20..27
    VPSRLQ  $32, Y12, Y13
    VMOVDQU 96(BX), Y14              // group 4: taps 28..35, zero past 31
    VPSRLQ  $32, Y14, Y15
    MOVLQSX -4(DI), R13              // out[i-1]
    MOVLQSX -8(DI), R15              // out[i-2]

lpcdec_loop:
    VMOVDQU -48(DI), Y0              // out[i-12..i-5]
    VPMULDQ Y8, Y0, Y1               // even lanes products
    VPSRLQ  $32, Y0, Y0
    VPMULDQ Y9, Y0, Y0               // odd lanes products
    VPADDQ  Y0, Y1, Y1               // Y1 = sum of the vector taps (int64x4)
    CMPQ DX, $2
    JLT  lpcdec_reduce               // 1 group
    JEQ  lpcdec_group2
    CMPQ DX, $3
    JEQ  lpcdec_group3
    VMOVDQU -144(DI), Y0             // out[i-36..i-29]
    VPMULDQ Y14, Y0, Y2
    VPSRLQ  $32, Y0, Y0
    VPMULDQ Y15, Y0, Y0
    VPADDQ  Y2, Y1, Y1
    VPADDQ  Y0, Y1, Y1
lpcdec_group3:
    VMOVDQU -112(DI), Y0             // out[i-28..i-21]
    VPMULDQ Y12, Y0, Y2
    VPSRLQ  $32, Y0, Y0
    VPMULDQ Y13, Y0, Y0
    VPADDQ  Y2, Y1, Y1
    VPADDQ  Y0, Y1, Y1
lpcdec_group2:
    VMOVDQU -80(DI), Y0              // out[i-20..i-13]
    VPMULDQ Y10, Y0, Y2
    VPSRLQ  $32, Y0, Y0
    VPMULDQ Y11, Y0, Y0
    VPADDQ  Y2, Y1, Y1
    VPADDQ  Y0, Y1, Y1
lpcdec_reduce:
    VEXTRACTI128 $1, Y1, X2          // high 128
    VPADDQ X2, X1, X1                // [s0,s1] = low2 + high2
    VPUNPCKHQDQ X1, X1, X2           // [s1,s1]
    VPADDQ X2, X1, X1                // low qword = s0 + s1
    VMOVQ  X1, AX                    // AX = sum, scalar taps still to come

    MOVLQSX -16(DI), BX              // out[i-4]
    IMULQ   R12, BX
    ADDQ    BX, AX
    MOVLQSX -12(DI), BX              // out[i-3]
    IMULQ   R11, BX
    ADDQ    BX, AX
    MOVQ    R15, BX                  // out[i-2]
    IMULQ   R10, BX
    ADDQ    BX, AX
    MOVQ    R13, R15                 // out[i-1] is out[i-2] of the next sample
    IMULQ   R9, R13                  // last, it waits for the previous sample
    ADDQ    R13, AX

    SARXQ   CX, AX, AX               // pred = sum >> shift (arithmetic)
    ADDL    (SI)(DI*1), AX           // + residual[i] (low 32), read before the store
    MOVL    AX, (DI)                 // out[i]
    MOVLQSX AX, R13
    ADDQ $4, DI
    CMPQ DI, R8
    JB   lpcdec_loop
    VZEROUPPER
    RET

// func zigzagSumMaxAVX2(res []int32) (sum uint64, maxU uint32)
// Sum and unsigned maximum of the zigzag fold u = (r<<1) ^ (r>>31) over res. The
// even and the odd 32-bit lanes of u are zero-extended apart and summed in two
// int64x4 accumulators, so the sum cannot wrap; VPMAXUD keeps the maximum. The
// (n mod 8) trailing residuals are folded in with a scalar tail. The dispatch
// gates len(res) >= 8 (>=1 full block).
TEXT ·zigzagSumMaxAVX2(SB), NOSPLIT, $0-36
    MOVQ res_base+0(FP), SI
    MOVQ res_len+8(FP), CX
    VPXOR Y7, Y7, Y7                 // zero, blended over the odd lanes
    VPXOR Y8, Y8, Y8                 // sum of the odd lanes
    VPXOR Y9, Y9, Y9                 // sum of the even lanes
    VPXOR Y10, Y10, Y10              // lanewise max
    MOVQ CX, BX
    SHRQ $3, BX                      // BX = full 8-element blocks (>=1)
zzsm_loop:
    VMOVDQU (SI), Y0
    VPADDD Y0, Y0, Y1                // r << 1
    VPSRAD $31, Y0, Y0               // r >> 31
    VPXOR  Y0, Y1, Y1                // u
    VPMAXUD Y1, Y10, Y10
    VPSRLQ $32, Y1, Y2               // odd lanes
    VPBLENDD $0xAA, Y7, Y1, Y1       // even lanes
    VPADDQ Y2, Y8, Y8
    VPADDQ Y1, Y9, Y9
    ADDQ $32, SI
    DECQ BX
    JNZ  zzsm_loop

    VPADDQ Y9, Y8, Y8
    VEXTRACTI128 $1, Y8, X0
    VPADDQ X0, X8, X0
    VPSHUFD $0xEE, X0, X1
    VPADDQ X1, X0, X0
    VMOVQ X0, AX                     // AX = sum
    VEXTRACTI128 $1, Y10, X0
    VPMAXUD X0, X10, X0
    VPSHUFD $0xEE, X0, X1
    VPMAXUD X1, X0, X0
    VPSHUFD $0x55, X0, X1
    VPMAXUD X1, X0, X0
    VMOVD X0, DX                     // EDX = max
    ANDQ $7, CX
    JZ   zzsm_done
zzsm_tail:
    MOVL (SI), R10
    MOVL R10, R11
    SHLL $1, R10
    SARL $31, R11
    XORL R11, R10                    // u, zero-extended to 64 bits
    ADDQ R10, AX
    CMPL R10, DX
    CMOVLHI R10, DX                  // unsigned max
    ADDQ $4, SI
    DECQ CX
    JNZ  zzsm_tail

zzsm_done:
    MOVQ AX, sum+24(FP)
    MOVL DX, maxU+32(FP)
    VZEROUPPER
    RET

// riceTailMask is eight all-ones words followed by eight zero words. Loading 8
// words at riceTailMask+32-4*t gives a VPMASKMOVD mask for t elements.
DATA riceTailMask<>+0(SB)/8, $0xffffffffffffffff
DATA riceTailMask<>+8(SB)/8, $0xffffffffffffffff
DATA riceTailMask<>+16(SB)/8, $0xffffffffffffffff
DATA riceTailMask<>+24(SB)/8, $0xffffffffffffffff
DATA riceTailMask<>+32(SB)/8, $0
DATA riceTailMask<>+40(SB)/8, $0
DATA riceTailMask<>+48(SB)/8, $0
DATA riceTailMask<>+56(SB)/8, $0
GLOBL riceTailMask<>(SB), RODATA|NOPTR, $64

// func riceSums8AVX2(sums *[8]uint64, res []int32, kLo uint)
// Eight adjacent columns of the Rice cost table, sums[j] = sum of
// zigzag(res[i]) >> (kLo+j). Each column adds up in the eight 32-bit lanes of one
// register (Y8..Y15), so every column total must be below 2^32; RiceSums8 checks
// that. The trailing (n mod 8) residuals take one more pass through the loop body
// behind a masked load, which reads nothing past res and leaves zeros in the
// other lanes. Works for any length, 0 included.
TEXT ·riceSums8AVX2(SB), NOSPLIT, $0-40
    MOVQ sums+0(FP), DI
    MOVQ res_base+8(FP), SI
    MOVQ res_len+16(FP), CX
    MOVQ kLo+32(FP), AX
    VMOVQ AX, X7                     // shift count
    VPXOR Y8, Y8, Y8
    VPXOR Y9, Y9, Y9
    VPXOR Y10, Y10, Y10
    VPXOR Y11, Y11, Y11
    VPXOR Y12, Y12, Y12
    VPXOR Y13, Y13, Y13
    VPXOR Y14, Y14, Y14
    VPXOR Y15, Y15, Y15
    MOVQ CX, BX
    SHRQ $3, BX                      // BX = full 8-element blocks
    JZ   rice8_tail
rice8_loop:
    VMOVDQU (SI), Y0
rice8_block:
    VPADDD Y0, Y0, Y1                // r << 1
    VPSRAD $31, Y0, Y0               // r >> 31
    VPXOR  Y0, Y1, Y1                // zigzag
    VPSRLD X7, Y1, Y1                // u = zigzag >> kLo
    VPADDD Y1, Y8, Y8
    VPSRLD $1, Y1, Y2
    VPADDD Y2, Y9, Y9
    VPSRLD $2, Y1, Y3
    VPADDD Y3, Y10, Y10
    VPSRLD $3, Y1, Y4
    VPADDD Y4, Y11, Y11
    VPSRLD $4, Y1, Y5
    VPADDD Y5, Y12, Y12
    VPSRLD $5, Y1, Y2
    VPADDD Y2, Y13, Y13
    VPSRLD $6, Y1, Y3
    VPADDD Y3, Y14, Y14
    VPSRLD $7, Y1, Y4
    VPADDD Y4, Y15, Y15
    ADDQ $32, SI
    DECQ BX
    JNZ  rice8_loop

rice8_tail:
    ANDQ $7, CX                      // CX = trailing residuals, 0 on the second visit
    JZ   rice8_fold
    LEAQ riceTailMask<>+32(SB), BX
    SHLQ $2, CX
    SUBQ CX, BX
    VMOVDQU (BX), Y6
    VPMASKMOVD (SI), Y6, Y0
    XORL CX, CX
    MOVL $1, BX
    JMP  rice8_block

    // Add up the eight lanes of each column and widen the totals.
rice8_fold:
    VPHADDD Y9, Y8, Y0
    VPHADDD Y11, Y10, Y1
    VPHADDD Y13, Y12, Y2
    VPHADDD Y15, Y14, Y3
    VPHADDD Y1, Y0, Y0               // columns 0..3, once per 128-bit half
    VPHADDD Y3, Y2, Y2               // columns 4..7, once per 128-bit half
    VPERM2I128 $0x20, Y2, Y0, Y4
    VPERM2I128 $0x31, Y2, Y0, Y5
    VPADDD Y5, Y4, Y4                // columns 0..7
    VEXTRACTI128 $1, Y4, X5
    VPMOVZXDQ X4, Y4
    VPMOVZXDQ X5, Y5
    VMOVDQU Y4, (DI)
    VMOVDQU Y5, 32(DI)
    VZEROUPPER
    RET

// func fixedAbsSums32AVX2(src []int32, sums *[5]uint64) (orAbs uint32)
// Absolute sums of the finite differences of orders 0..4 over src[4:], in 32-bit
// lanes. src[0..3] is only read as history; FixedAbsSums adds those samples, the
// tail, and the check on orAbs. len(src)-4 must be a multiple of 8 and at least 8.
//
// orAbs is the OR of |src[i]| for i >= 4, so it is at least 1<<25 exactly when
// some such |src[i]| is. Below that bound nothing here wraps: a 4th difference is
// at most 16*(2^25-1), and eight of them, the most a lane adds up before it is
// widened into the int64x4 totals, stay below 2^32. |MinInt32| is 2^31 unsigned.
//
// The body reads five overlapping windows (at byte offsets 0,-4,-8,-12,-16 around
// &src[i]) and differences them in a triangular cascade, one order per level.
TEXT ·fixedAbsSums32AVX2(SB), NOSPLIT, $0-36
    MOVQ src_base+0(FP), SI
    MOVQ src_len+8(FP), CX
    MOVQ sums+24(FP), DI
    SUBQ $4, CX
    SHRQ $3, CX                      // CX = 8-element blocks left
    ADDQ $16, SI                     // SI = &src[4]
    VPXOR Y10, Y10, Y10              // Y10..Y14 = int64x4 totals of orders 0..4
    VPXOR Y11, Y11, Y11
    VPXOR Y12, Y12, Y12
    VPXOR Y13, Y13, Y13
    VPXOR Y14, Y14, Y14
    VPXOR Y15, Y15, Y15              // OR of the magnitudes
fas32_outer:
    MOVQ $8, BX
    CMPQ CX, BX
    CMOVQLT CX, BX                   // BX = min(CX, 8) blocks until the next widening
    SUBQ BX, CX
    VPXOR Y5, Y5, Y5                 // Y5..Y9 = int32x8 sums of orders 0..4
    VPXOR Y6, Y6, Y6
    VPXOR Y7, Y7, Y7
    VPXOR Y8, Y8, Y8
    VPXOR Y9, Y9, Y9
fas32_inner:
    VMOVDQU (SI), Y0
    VMOVDQU -4(SI), Y1
    VMOVDQU -8(SI), Y2
    VMOVDQU -12(SI), Y3
    VPABSD Y0, Y4                    // |e0|
    VPOR   Y4, Y15, Y15
    VPADDD Y4, Y5, Y5
    VPSUBD Y1, Y0, Y0
    VPSUBD Y2, Y1, Y1
    VPSUBD Y3, Y2, Y2
    VPSUBD -16(SI), Y3, Y3
    VPABSD Y0, Y4                    // |e1|
    VPADDD Y4, Y6, Y6
    VPSUBD Y1, Y0, Y0
    VPSUBD Y2, Y1, Y1
    VPSUBD Y3, Y2, Y2
    VPABSD Y0, Y4                    // |e2|
    VPADDD Y4, Y7, Y7
    VPSUBD Y1, Y0, Y0
    VPSUBD Y2, Y1, Y1
    VPABSD Y0, Y4                    // |e3|
    VPADDD Y4, Y8, Y8
    VPSUBD Y1, Y0, Y0
    VPABSD Y0, Y4                    // |e4|
    VPADDD Y4, Y9, Y9
    ADDQ $32, SI
    DECQ BX
    JNZ  fas32_inner

    // Widen: add the odd and the even 32-bit lanes of each sum to its total.
    VPXOR Y3, Y3, Y3
    VPSRLQ $32, Y5, Y0
    VPBLENDD $0xAA, Y3, Y5, Y5
    VPADDQ Y0, Y10, Y10
    VPADDQ Y5, Y10, Y10
    VPSRLQ $32, Y6, Y0
    VPBLENDD $0xAA, Y3, Y6, Y6
    VPADDQ Y0, Y11, Y11
    VPADDQ Y6, Y11, Y11
    VPSRLQ $32, Y7, Y0
    VPBLENDD $0xAA, Y3, Y7, Y7
    VPADDQ Y0, Y12, Y12
    VPADDQ Y7, Y12, Y12
    VPSRLQ $32, Y8, Y0
    VPBLENDD $0xAA, Y3, Y8, Y8
    VPADDQ Y0, Y13, Y13
    VPADDQ Y8, Y13, Y13
    VPSRLQ $32, Y9, Y0
    VPBLENDD $0xAA, Y3, Y9, Y9
    VPADDQ Y0, Y14, Y14
    VPADDQ Y9, Y14, Y14
    TESTQ CX, CX
    JNZ  fas32_outer

    // Fold the four lanes of each total: orders 0..3 together, then order 4.
    VPUNPCKLQDQ Y11, Y10, Y0
    VPUNPCKHQDQ Y11, Y10, Y1
    VPADDQ Y1, Y0, Y0
    VPUNPCKLQDQ Y13, Y12, Y2
    VPUNPCKHQDQ Y13, Y12, Y3
    VPADDQ Y3, Y2, Y2
    VPERM2I128 $0x20, Y2, Y0, Y4
    VPERM2I128 $0x31, Y2, Y0, Y5
    VPADDQ Y5, Y4, Y4
    VMOVDQU Y4, (DI)
    VEXTRACTI128 $1, Y14, X0
    VPADDQ X0, X14, X0
    VPSHUFD $0xEE, X0, X1
    VPADDQ X1, X0, X0
    VMOVQ X0, 32(DI)

    VEXTRACTI128 $1, Y15, X0
    VPOR X0, X15, X0
    VPSHUFD $0xEE, X0, X1
    VPOR X1, X0, X0
    VPSHUFD $0x55, X0, X1
    VPOR X1, X0, X0
    VMOVD X0, AX
    MOVL AX, orAbs+32(FP)
    VZEROUPPER
    RET

// func minMaxAVX2(res []int32) (minVal, maxVal int32)
// Signed int32 min and max over res in one pass. The dispatch gates len(res) >=
// 8, so at least one full 8-element block exists: the min and max accumulators
// start from block 0 and fold the remaining full blocks with VPMINSD/VPMAXSD,
// then a horizontal reduce collapses the 8 lanes to a scalar and a scalar tail
// folds the (n mod 8) remainder. Every compare is signed (VPMINSD/VPMAXSD and
// the CMPL tail), so the int32 sign bit is honored exactly like minMaxGo.
TEXT ·minMaxAVX2(SB), NOSPLIT, $0-32
    MOVQ res_base+0(FP), R8
    MOVQ res_len+8(FP), CX           // n (>=8)
    MOVQ CX, R9
    SHRQ $3, R9                      // R9 = full 8-element blocks (>=1)
    VMOVDQU (R8), Y0                 // min acc = block 0
    VMOVDQU (R8), Y1                 // max acc = block 0
    MOVQ R9, AX                      // block counter
    DECQ AX                          // blocks remaining after block 0
    JZ   mm_reduce                   // single block: accumulators already hold it
    LEAQ 32(R8), SI                  // working res ptr at block 1
mm_loop:
    VMOVDQU (SI), Y2
    VPMINSD Y2, Y0, Y0               // Y0 = lanewise min(Y2, Y0)
    VPMAXSD Y2, Y1, Y1               // Y1 = lanewise max(Y2, Y1)
    ADDQ $32, SI
    DECQ AX
    JNZ  mm_loop

mm_reduce:

    // horizontal min of Y0 -> AX (low 32 bits), max of Y1 -> DX (low 32 bits)
    VEXTRACTI128 $1, Y0, X3
    VPMINSD X3, X0, X0               // fold lanes 4..7 into 0..3
    VPSHUFD $0x4E, X0, X3           // swap 64-bit halves
    VPMINSD X3, X0, X0
    VPSHUFD $0xB1, X0, X3           // swap 32-bit within pairs
    VPMINSD X3, X0, X0              // lane0 = min over all 8 lanes
    VMOVQ X0, AX                     // EAX = running min

    VEXTRACTI128 $1, Y1, X3
    VPMAXSD X3, X1, X1
    VPSHUFD $0x4E, X1, X3
    VPMAXSD X3, X1, X1
    VPSHUFD $0xB1, X1, X3
    VPMAXSD X3, X1, X1
    VMOVQ X1, DX                     // EDX = running max

    // scalar tail: (n mod 8) residuals at &res[fullBlocks*8]
    MOVQ CX, BX
    ANDQ $7, BX
    JZ   mm_done
    MOVQ R9, R10
    SHLQ $5, R10                     // fullBlocks * 32 bytes
    ADDQ R8, R10                     // tail ptr
mm_tail:
    MOVL (R10), R11                  // r (32-bit)
    CMPL R11, AX
    JGE  mm_tail_max
    MOVL R11, AX                     // r < min -> new min
mm_tail_max:
    CMPL R11, DX
    JLE  mm_tail_next
    MOVL R11, DX                     // r > max -> new max
mm_tail_next:
    ADDQ $4, R10
    DECQ BX
    JNZ  mm_tail

mm_done:
    MOVL AX, minVal+24(FP)
    MOVL DX, maxVal+28(FP)
    VZEROUPPER
    RET
