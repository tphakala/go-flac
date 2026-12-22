//go:build arm64

#include "textflag.h"

// int32 (de)interleave on ARM64 (NEON / ASIMD).
//
// ZIP1/ZIP2/UZP1/UZP2 on .4S operands and the VLD1/VST1 .S4 loads/stores all
// move 32-bit lanes by bit pattern, so these kernels are the int32 counterparts
// of interleave2NEON / deinterleave2NEON in ../f32/f32_arm64.s with identical
// vector bodies; only the scalar tails differ (integer MOVW instead of FMOVS).
// The ZIP/UZP instructions are hand-encoded as WORD because the Go assembler
// lacks mnemonics for them; the trailing comment is the decoded form and is
// cross-checked by asmcheck_test.go.

// func interleave2NEON(dst, a, b []int32)
// Interleaves: dst[0]=a[0], dst[1]=b[0], dst[2]=a[1], dst[3]=b[1], ...
TEXT ·interleave2NEON(SB), NOSPLIT, $0-72
    MOVD dst_base+0(FP), R0    // dst pointer
    MOVD a_base+24(FP), R1     // a pointer
    MOVD a_len+32(FP), R3      // n = len(a)
    MOVD b_base+48(FP), R2     // b pointer

    // Process 4 pairs at a time
    LSR $2, R3, R4             // R4 = n / 4
    CBZ R4, interleave2_neon_remainder

interleave2_neon_loop4:
    VLD1.P 16(R1), [V0.S4]     // V0 = [a0, a1, a2, a3]
    VLD1.P 16(R2), [V1.S4]     // V1 = [b0, b1, b2, b3]
    WORD $0x4E813802           // ZIP1 V2.4S, V0.4S, V1.4S -> [a0, b0, a1, b1]
    WORD $0x4E817803           // ZIP2 V3.4S, V0.4S, V1.4S -> [a2, b2, a3, b3]
    VST1.P [V2.S4], 16(R0)     // Store [a0, b0, a1, b1]
    VST1.P [V3.S4], 16(R0)     // Store [a2, b2, a3, b3]
    SUB $1, R4
    CBNZ R4, interleave2_neon_loop4

interleave2_neon_remainder:
    AND $3, R3
    CBZ R3, interleave2_neon_done

interleave2_neon_loop1:
    MOVW (R1), R5
    MOVW (R2), R6
    MOVW R5, (R0)
    MOVW R6, 4(R0)
    ADD $4, R1
    ADD $4, R2
    ADD $8, R0
    SUB $1, R3
    CBNZ R3, interleave2_neon_loop1

interleave2_neon_done:
    RET

// func deinterleave2NEON(a, b, src []int32)
// Deinterleaves: a[0]=src[0], b[0]=src[1], a[1]=src[2], b[1]=src[3], ...
TEXT ·deinterleave2NEON(SB), NOSPLIT, $0-72
    MOVD a_base+0(FP), R0      // a pointer
    MOVD a_len+8(FP), R3       // n = len(a)
    MOVD b_base+24(FP), R1     // b pointer
    MOVD src_base+48(FP), R2   // src pointer

    // Process 4 pairs at a time
    LSR $2, R3, R4             // R4 = n / 4
    CBZ R4, deinterleave2_neon_remainder

deinterleave2_neon_loop4:
    VLD1.P 16(R2), [V0.S4]     // V0 = [a0, b0, a1, b1]
    VLD1.P 16(R2), [V1.S4]     // V1 = [a2, b2, a3, b3]
    WORD $0x4E811802           // UZP1 V2.4S, V0.4S, V1.4S -> [a0, a1, a2, a3]
    WORD $0x4E815803           // UZP2 V3.4S, V0.4S, V1.4S -> [b0, b1, b2, b3]
    VST1.P [V2.S4], 16(R0)     // Store a
    VST1.P [V3.S4], 16(R1)     // Store b
    SUB $1, R4
    CBNZ R4, deinterleave2_neon_loop4

deinterleave2_neon_remainder:
    AND $3, R3
    CBZ R3, deinterleave2_neon_done

deinterleave2_neon_loop1:
    MOVW (R2), R5
    MOVW 4(R2), R6
    MOVW R5, (R0)
    MOVW R6, (R1)
    ADD $8, R2
    ADD $4, R0
    ADD $4, R1
    SUB $1, R3
    CBNZ R3, deinterleave2_neon_loop1

deinterleave2_neon_done:
    RET

// Arithmetic, decorrelation and fixed-predictor kernels (NEON / ASIMD).
//
// These do integer ALU work on .4S vectors (4 int32/iter): ADD/SUB/SSHR/SHL and
// the AND/ORR/MOVI used for the mid/side parity bit. The Go assembler has no
// mnemonics for these vector ops, so they are hand-encoded as WORD with the
// decoded GNU form in the trailing comment (cross-checked by asmcheck_test.go).
// Each vector lane is 32 bits, so the SIMD path wraps exactly like the int32 Go
// reference; the scalar tails use the W-register (32-bit) ALU forms (ADDW/SUBW/
// ASRW/...) so they wrap identically. Dispatched from i32_arm64.go gated on the
// NEON CPU feature, with the pure-Go reference as the fallback.

// func addNEON(dst, a, b []int32)
TEXT ·addNEON(SB), NOSPLIT, $0-72
    MOVD dst_base+0(FP), R0
    MOVD dst_len+8(FP), R3
    MOVD a_base+24(FP), R1
    MOVD b_base+48(FP), R2

    LSR $2, R3, R4
    CBZ R4, add_neon_remainder

add_neon_loop4:
    VLD1.P 16(R1), [V0.S4]
    VLD1.P 16(R2), [V1.S4]
    WORD $0x4EA18402           // ADD V2.4S, V0.4S, V1.4S
    VST1.P [V2.S4], 16(R0)
    SUB $1, R4
    CBNZ R4, add_neon_loop4

add_neon_remainder:
    AND $3, R3
    CBZ R3, add_neon_done

add_neon_loop1:
    MOVW (R1), R5
    MOVW (R2), R6
    ADDW R6, R5, R5
    MOVW R5, (R0)
    ADD $4, R1
    ADD $4, R2
    ADD $4, R0
    SUB $1, R3
    CBNZ R3, add_neon_loop1

add_neon_done:
    RET

// func subNEON(dst, a, b []int32)
TEXT ·subNEON(SB), NOSPLIT, $0-72
    MOVD dst_base+0(FP), R0
    MOVD dst_len+8(FP), R3
    MOVD a_base+24(FP), R1
    MOVD b_base+48(FP), R2

    LSR $2, R3, R4
    CBZ R4, sub_neon_remainder

sub_neon_loop4:
    VLD1.P 16(R1), [V0.S4]
    VLD1.P 16(R2), [V1.S4]
    WORD $0x6EA18402           // SUB V2.4S, V0.4S, V1.4S
    VST1.P [V2.S4], 16(R0)
    SUB $1, R4
    CBNZ R4, sub_neon_loop4

sub_neon_remainder:
    AND $3, R3
    CBZ R3, sub_neon_done

sub_neon_loop1:
    MOVW (R1), R5
    MOVW (R2), R6
    SUBW R6, R5, R5
    MOVW R5, (R0)
    ADD $4, R1
    ADD $4, R2
    ADD $4, R0
    SUB $1, R3
    CBNZ R3, sub_neon_loop1

sub_neon_done:
    RET

// func midSideEncodeNEON(mid, side, left, right []int32)
// mid = (left + right) >> 1 (arithmetic), side = left - right
TEXT ·midSideEncodeNEON(SB), NOSPLIT, $0-96
    MOVD mid_base+0(FP), R0
    MOVD mid_len+8(FP), R3
    MOVD side_base+24(FP), R1
    MOVD left_base+48(FP), R2
    MOVD right_base+72(FP), R5

    LSR $2, R3, R4
    CBZ R4, mse_neon_remainder

mse_neon_loop4:
    VLD1.P 16(R2), [V0.S4]     // left
    VLD1.P 16(R5), [V1.S4]     // right
    WORD $0x4EA18402           // ADD V2.4S, V0.4S, V1.4S   (left + right)
    WORD $0x4F3F0442           // SSHR V2.4S, V2.4S, #1      ((left+right)>>1)
    VST1.P [V2.S4], 16(R0)     // mid
    WORD $0x6EA18403           // SUB V3.4S, V0.4S, V1.4S    (left - right)
    VST1.P [V3.S4], 16(R1)     // side
    SUB $1, R4
    CBNZ R4, mse_neon_loop4

mse_neon_remainder:
    AND $3, R3
    CBZ R3, mse_neon_done

mse_neon_loop1:
    MOVW (R2), R6              // left
    MOVW (R5), R7             // right
    ADDW R7, R6, R8           // left + right
    ASRW $1, R8, R8           // >> 1 arithmetic
    MOVW R8, (R0)             // mid
    SUBW R7, R6, R9           // left - right
    MOVW R9, (R1)             // side
    ADD $4, R2
    ADD $4, R5
    ADD $4, R0
    ADD $4, R1
    SUB $1, R3
    CBNZ R3, mse_neon_loop1

mse_neon_done:
    RET

// func midSideDecodeNEON(left, right, mid, side []int32)
// sum = (mid<<1)|(side&1); left = (sum+side)>>1; right = (sum-side)>>1
TEXT ·midSideDecodeNEON(SB), NOSPLIT, $0-96
    MOVD left_base+0(FP), R0
    MOVD left_len+8(FP), R3
    MOVD right_base+24(FP), R1
    MOVD mid_base+48(FP), R2
    MOVD side_base+72(FP), R5

    LSR $2, R3, R4
    CBZ R4, msd_neon_remainder
    WORD $0x4F000424           // MOVI V4.4S, #0x1   (per-lane parity mask)

msd_neon_loop4:
    VLD1.P 16(R2), [V0.S4]     // mid
    VLD1.P 16(R5), [V1.S4]     // side
    WORD $0x4F215402           // SHL V2.4S, V0.4S, #1        (mid << 1)
    WORD $0x4E241C23           // AND V3.16B, V1.16B, V4.16B  (side & 1)
    WORD $0x4EA31C42           // ORR V2.16B, V2.16B, V3.16B  (sum)
    WORD $0x4EA18445           // ADD V5.4S, V2.4S, V1.4S     (sum + side)
    WORD $0x4F3F04A5           // SSHR V5.4S, V5.4S, #1       (left)
    VST1.P [V5.S4], 16(R0)
    WORD $0x6EA18446           // SUB V6.4S, V2.4S, V1.4S     (sum - side)
    WORD $0x4F3F04C6           // SSHR V6.4S, V6.4S, #1       (right)
    VST1.P [V6.S4], 16(R1)
    SUB $1, R4
    CBNZ R4, msd_neon_loop4

msd_neon_remainder:
    AND $3, R3
    CBZ R3, msd_neon_done

msd_neon_loop1:
    MOVW (R2), R6              // mid
    MOVW (R5), R7             // side
    LSLW $1, R6, R8           // mid << 1
    ANDW $1, R7, R9           // side & 1
    ORRW R9, R8, R8           // sum
    ADDW R7, R8, R10
    ASRW $1, R10, R10         // (sum+side)>>1
    MOVW R10, (R0)            // left
    SUBW R7, R8, R11
    ASRW $1, R11, R11         // (sum-side)>>1
    MOVW R11, (R1)            // right
    ADD $4, R2
    ADD $4, R5
    ADD $4, R0
    ADD $4, R1
    SUB $1, R3
    CBNZ R3, msd_neon_loop1

msd_neon_done:
    RET

// func diff1NEON(dst, src []int32)
// dst[0]=src[0]; dst[n]=src[n]-src[n-1]
TEXT ·diff1NEON(SB), NOSPLIT, $0-48
    MOVD dst_base+0(FP), R0
    MOVD src_base+24(FP), R1
    MOVD src_len+32(FP), R3

    MOVW (R1), R5
    MOVW R5, (R0)              // warm-up dst[0]=src[0]
    SUB $1, R3, R3             // residual count = len-1
    CBZ R3, diff1_neon_done
    ADD $4, R0                 // &dst[1]
    ADD $4, R1, R6             // R6 = &src[1] (src[n]); R1 = &src[0] (src[n-1])

    LSR $2, R3, R4
    CBZ R4, diff1_neon_remainder

diff1_neon_loop4:
    VLD1.P 16(R6), [V0.S4]     // src[n]
    VLD1.P 16(R1), [V1.S4]     // src[n-1]
    WORD $0x6EA18402           // SUB V2.4S, V0.4S, V1.4S
    VST1.P [V2.S4], 16(R0)
    SUB $1, R4
    CBNZ R4, diff1_neon_loop4

diff1_neon_remainder:
    AND $3, R3
    CBZ R3, diff1_neon_done

diff1_neon_loop1:
    MOVW (R6), R5
    MOVW (R1), R7
    SUBW R7, R5, R5
    MOVW R5, (R0)
    ADD $4, R6
    ADD $4, R1
    ADD $4, R0
    SUB $1, R3
    CBNZ R3, diff1_neon_loop1

diff1_neon_done:
    RET

// func diff2NEON(dst, src []int32)
// dst[0:2]=src[0:2]; dst[n]=(v0+v2)-2*v1 where v0=src[n],v1=src[n-1],v2=src[n-2]
TEXT ·diff2NEON(SB), NOSPLIT, $0-48
    MOVD dst_base+0(FP), R0
    MOVD src_base+24(FP), R1
    MOVD src_len+32(FP), R3

    MOVW (R1), R5
    MOVW R5, (R0)
    MOVW 4(R1), R5
    MOVW R5, 4(R0)             // warm-up dst[0:2]=src[0:2]
    SUB $2, R3, R3             // residual count = len-2
    ADD $8, R0                 // &dst[2]
    ADD $8, R1, R5             // pv0 = &src[2]
    ADD $4, R1, R6             // pv1 = &src[1]; R1 = pv2 = &src[0]

    LSR $2, R3, R4
    CBZ R4, diff2_neon_remainder

diff2_neon_loop4:
    VLD1.P 16(R5), [V0.S4]     // v0
    VLD1.P 16(R1), [V2.S4]     // v2
    WORD $0x4EA28403           // ADD V3.4S, V0.4S, V2.4S   (v0 + v2)
    VLD1.P 16(R6), [V1.S4]     // v1
    WORD $0x4F215424           // SHL V4.4S, V1.4S, #1      (2*v1)
    WORD $0x6EA48463           // SUB V3.4S, V3.4S, V4.4S   ((v0+v2) - 2*v1)
    VST1.P [V3.S4], 16(R0)
    SUB $1, R4
    CBNZ R4, diff2_neon_loop4

diff2_neon_remainder:
    AND $3, R3
    CBZ R3, diff2_neon_done

diff2_neon_loop1:
    MOVW (R5), R7              // v0
    MOVW (R6), R8             // v1
    LSLW $1, R8, R8           // 2*v1
    SUBW R8, R7, R7           // v0 - 2*v1
    MOVW (R1), R9             // v2
    ADDW R9, R7, R7           // + v2
    MOVW R7, (R0)
    ADD $4, R5
    ADD $4, R6
    ADD $4, R1
    ADD $4, R0
    SUB $1, R3
    CBNZ R3, diff2_neon_loop1

diff2_neon_done:
    RET

// func diff3NEON(dst, src []int32)
// dst[0:3]=src[0:3]; dst[n]=(v0-v3)-3*(v1-v2)
TEXT ·diff3NEON(SB), NOSPLIT, $0-48
    MOVD dst_base+0(FP), R0
    MOVD src_base+24(FP), R1
    MOVD src_len+32(FP), R3

    MOVW (R1), R5
    MOVW R5, (R0)
    MOVW 4(R1), R5
    MOVW R5, 4(R0)
    MOVW 8(R1), R5
    MOVW R5, 8(R0)             // warm-up dst[0:3]=src[0:3]
    SUB $3, R3, R3             // residual count = len-3
    ADD $12, R0                // &dst[3]
    ADD $12, R1, R5            // pv0 = &src[3]
    ADD $8, R1, R6             // pv1 = &src[2]
    ADD $4, R1, R7             // pv2 = &src[1]; R1 = pv3 = &src[0]

    LSR $2, R3, R4
    CBZ R4, diff3_neon_remainder

diff3_neon_loop4:
    VLD1.P 16(R5), [V0.S4]     // v0
    VLD1.P 16(R1), [V3.S4]     // v3
    WORD $0x6EA38400           // SUB V0.4S, V0.4S, V3.4S   (a = v0 - v3)
    VLD1.P 16(R6), [V1.S4]     // v1
    VLD1.P 16(R7), [V2.S4]     // v2
    WORD $0x6EA28421           // SUB V1.4S, V1.4S, V2.4S   (b = v1 - v2)
    WORD $0x4F215424           // SHL V4.4S, V1.4S, #1      (2*b)
    WORD $0x4EA18484           // ADD V4.4S, V4.4S, V1.4S   (3*b)
    WORD $0x6EA48400           // SUB V0.4S, V0.4S, V4.4S   (a - 3*b)
    VST1.P [V0.S4], 16(R0)
    SUB $1, R4
    CBNZ R4, diff3_neon_loop4

diff3_neon_remainder:
    AND $3, R3
    CBZ R3, diff3_neon_done

diff3_neon_loop1:
    MOVW (R5), R8             // v0
    MOVW (R1), R9             // v3
    SUBW R9, R8, R8           // v0 - v3
    MOVW (R6), R9             // v1
    MOVW (R7), R10            // v2
    SUBW R10, R9, R9          // b = v1 - v2
    LSLW $1, R9, R11
    ADDW R9, R11, R11         // 3*b
    SUBW R11, R8, R8          // (v0-v3) - 3*b
    MOVW R8, (R0)
    ADD $4, R5
    ADD $4, R6
    ADD $4, R7
    ADD $4, R1
    ADD $4, R0
    SUB $1, R3
    CBNZ R3, diff3_neon_loop1

diff3_neon_done:
    RET

// func diff4NEON(dst, src []int32)
// dst[0:4]=src[0:4]; dst[n]=(v0+v4)-4*(v1+v3)+6*v2
TEXT ·diff4NEON(SB), NOSPLIT, $0-48
    MOVD dst_base+0(FP), R0
    MOVD src_base+24(FP), R1
    MOVD src_len+32(FP), R3

    MOVW (R1), R5
    MOVW R5, (R0)
    MOVW 4(R1), R5
    MOVW R5, 4(R0)
    MOVW 8(R1), R5
    MOVW R5, 8(R0)
    MOVW 12(R1), R5
    MOVW R5, 12(R0)            // warm-up dst[0:4]=src[0:4]
    SUB $4, R3, R3             // residual count = len-4
    ADD $16, R0                // &dst[4]
    ADD $16, R1, R5            // pv0 = &src[4]
    ADD $12, R1, R6            // pv1 = &src[3]
    ADD $8, R1, R7             // pv2 = &src[2]
    ADD $4, R1, R8             // pv3 = &src[1]; R1 = pv4 = &src[0]

    LSR $2, R3, R4
    CBZ R4, diff4_neon_remainder

diff4_neon_loop4:
    VLD1.P 16(R5), [V0.S4]     // v0
    VLD1.P 16(R1), [V4.S4]     // v4
    WORD $0x4EA48400           // ADD V0.4S, V0.4S, V4.4S   (s04 = v0 + v4)
    VLD1.P 16(R6), [V1.S4]     // v1
    VLD1.P 16(R8), [V3.S4]     // v3
    WORD $0x4EA38421           // ADD V1.4S, V1.4S, V3.4S   (s13 = v1 + v3)
    WORD $0x4F225421           // SHL V1.4S, V1.4S, #2      (4*s13)
    WORD $0x6EA18400           // SUB V0.4S, V0.4S, V1.4S   (s04 - 4*s13)
    VLD1.P 16(R7), [V2.S4]     // v2
    WORD $0x4F225445           // SHL V5.4S, V2.4S, #2      (4*v2)
    WORD $0x4F215446           // SHL V6.4S, V2.4S, #1      (2*v2)
    WORD $0x4EA684A5           // ADD V5.4S, V5.4S, V6.4S   (6*v2)
    WORD $0x4EA58400           // ADD V0.4S, V0.4S, V5.4S   (+ 6*v2)
    VST1.P [V0.S4], 16(R0)
    SUB $1, R4
    CBNZ R4, diff4_neon_loop4

diff4_neon_remainder:
    AND $3, R3
    CBZ R3, diff4_neon_done

diff4_neon_loop1:
    MOVW (R5), R9             // v0
    MOVW (R1), R10            // v4
    ADDW R10, R9, R9          // s04
    MOVW (R6), R10            // v1
    MOVW (R8), R11            // v3
    ADDW R11, R10, R10        // s13
    LSLW $2, R10, R10         // 4*s13
    SUBW R10, R9, R9          // s04 - 4*s13
    MOVW (R7), R10            // v2
    LSLW $2, R10, R11         // 4*v2
    LSLW $1, R10, R10         // 2*v2
    ADDW R10, R11, R11        // 6*v2
    ADDW R11, R9, R9          // + 6*v2
    MOVW R9, (R0)
    ADD $4, R5
    ADD $4, R6
    ADD $4, R7
    ADD $4, R8
    ADD $4, R1
    ADD $4, R0
    SUB $1, R3
    CBNZ R3, diff4_neon_loop1

diff4_neon_done:
    RET

// func cumsumNEON(a []int32)
// In-place inclusive prefix sum: a[i] += a[i-1] for i in 1..n-1 (a[0] kept).
// This is the order-1 fixed-predictor restore and the building block the
// Restore1..Restore4 wrappers compose. Each .4S block computes a standalone
// 4-element inclusive prefix sum (two zero-filled EXT shift-adds), adds the
// running total of earlier blocks, then broadcasts its last lane as the next
// block's running total. The scalar tail reads the previous cumulative value
// from memory, so it needs no vector carry. EXT/DUP/MOVI and ADD .4S are
// hand-encoded as WORD (the Go assembler lacks these mnemonics); the trailing
// comment is the decoded form, cross-checked by asmcheck_test.go.
TEXT ·cumsumNEON(SB), NOSPLIT, $0-24
    MOVD a_base+0(FP), R0
    MOVD a_len+8(FP), R3

    LSR $2, R3, R4             // R4 = n / 4 (block count; >=1, dispatch gates n>=4)
    CBZ R4, cumsum_neon_remainder

    WORD $0x4F000407           // MOVI V7.4S, #0x0   (zero source for the EXT shifts)
    WORD $0x4F000408           // MOVI V8.4S, #0x0   (running carry = 0)

cumsum_neon_loop4:
    VLD1 (R0), [V0.S4]         // block [x0, x1, x2, x3]
    WORD $0x6E0060E1           // EXT V1.16B, V7.16B, V0.16B, #12   ([0, x0, x1, x2])
    WORD $0x4EA18400           // ADD V0.4S, V0.4S, V1.4S
    WORD $0x6E0040E1           // EXT V1.16B, V7.16B, V0.16B, #8    ([0, 0, y0, y1])
    WORD $0x4EA18400           // ADD V0.4S, V0.4S, V1.4S   (4-elem inclusive prefix)
    WORD $0x4EA88400           // ADD V0.4S, V0.4S, V8.4S   (+ carry from earlier blocks)
    VST1 [V0.S4], (R0)
    WORD $0x4E1C0408           // DUP V8.4S, V0.S[3]        (carry = last lane)
    ADD $16, R0
    SUB $1, R4
    CBNZ R4, cumsum_neon_loop4

cumsum_neon_remainder:
    AND $3, R3
    CBZ R3, cumsum_neon_done

    MOVW -4(R0), R5            // carry = previous cumulative value from memory

cumsum_neon_loop1:
    MOVW (R0), R6
    ADDW R5, R6, R6
    MOVW R6, (R0)
    MOVW R6, R5
    ADD $4, R0
    SUB $1, R3
    CBNZ R3, cumsum_neon_loop1

cumsum_neon_done:
    RET

// func lpcResidualEncodeNEON(res, samples, coeffs []int32, shift uint)
// Quantized-LPC encode FIR, vectorized across 4 output samples per iteration:
//
//	res[i] = samples[i] - int32((Σ_j coeffs[j]*samples[i-1-j]) >> shift)
//
// For each tap j the 4-sample window samples[i-1-j..i+2-j] is widened to int64
// (SMLAL on the low two lanes, SMLAL2 on the high two) and multiply-accumulated
// into two int64x2 accumulators. After the tap loop each accumulator is
// arithmetic-shifted right by shift (SSHL by the broadcast -shift, NEON's native
// signed 64-bit shift), the int64 predictions are narrowed back to int32 (XTN /
// XTN2) and subtracted from samples[i..i+3]. The first 'order' samples are the
// verbatim warm-up; the (n-order) mod 4 trailing outputs use a scalar int64
// recurrence. The dispatch guarantees order >= 1 and n-order >= 4.
TEXT ·lpcResidualEncodeNEON(SB), NOSPLIT, $0-80
    MOVD res_base+0(FP), R0
    MOVD res_len+8(FP), R4           // n
    MOVD samples_base+24(FP), R1
    MOVD coeffs_base+48(FP), R2
    MOVD coeffs_len+56(FP), R3       // order
    MOVD shift+72(FP), R6

    // warm-up: res[0:order] = samples[0:order]
    MOVD R1, R10
    MOVD R0, R11
    MOVD R3, R9
lpcenc_neon_warmup:
    MOVW.P 4(R10), R12
    MOVW.P R12, 4(R11)
    SUB $1, R9
    CBNZ R9, lpcenc_neon_warmup

    SUB $1, R3, R10
    LSL $2, R10, R10
    ADD R1, R10, R5                  // winBase = &samples[order-1]
    LSL $2, R3, R10
    ADD R0, R10, R0                  // R0 = &res[order]
    SUB R3, R4, R4                   // residual count = n - order
    LSR $2, R4, R7                   // R7 = full 4-blocks
    AND $3, R4, R8                   // R8 = remaining tail outputs
    NEG R6, R12
    WORD $0x4e080d84                 // DUP V4.2D, X12   (-shift, for the SSHL)

    CBZ R7, lpcenc_neon_tail
lpcenc_neon_block:
    WORD $0x6f00e400                 // MOVI V0.2D, #0x0   (acc_lo = 0)
    WORD $0x6f00e401                 // MOVI V1.2D, #0x0   (acc_hi = 0)
    MOVD R5, R10                     // window ptr = winBase - j*4
    MOVD R2, R11                     // coeff ptr
    MOVD R3, R9                      // j = order
lpcenc_neon_tap:
    VLD1 (R10), [V2.S4]              // S = samples[i-1-j..i+2-j]
    MOVW (R11), R12                  // coeff[j]
    WORD $0x4e040d83                 // DUP V3.4S, W12
    WORD $0x0ea38040                 // SMLAL V0.2D, V2.2S, V3.2S
    WORD $0x4ea38041                 // SMLAL2 V1.2D, V2.4S, V3.4S
    ADD $4, R11
    SUB $4, R10
    SUB $1, R9
    CBNZ R9, lpcenc_neon_tap

    WORD $0x4ee44400                 // SSHL V0.2D, V0.2D, V4.2D   (>>shift arithmetic)
    WORD $0x4ee44421                 // SSHL V1.2D, V1.2D, V4.2D
    WORD $0x0ea12805                 // XTN V5.2S, V0.2D
    WORD $0x4ea12825                 // XTN2 V5.4S, V1.2D
    ADD $4, R5, R10                  // &samples[i]
    VLD1 (R10), [V6.S4]              // samples[i..i+3]
    WORD $0x6ea584c6                 // SUB V6.4S, V6.4S, V5.4S    (res = samples - pred)
    VST1.P [V6.S4], 16(R0)
    ADD $16, R5                      // winBase += 4 samples
    SUB $1, R7
    CBNZ R7, lpcenc_neon_block

lpcenc_neon_tail:
    CBZ R8, lpcenc_neon_done
lpcenc_neon_tail_out:
    MOVD ZR, R4                      // acc = 0 (int64)
    MOVD R5, R10                     // window ptr
    MOVD R2, R11                     // coeff ptr
    MOVD R3, R9                      // j = order
lpcenc_neon_tail_tap:
    MOVW (R10), R12                  // sign-extend samples[i-1-j]
    MOVW (R11), R13                  // sign-extend coeff[j]
    MUL R12, R13, R13
    ADD R13, R4, R4                  // acc += coeff[j]*samples[i-1-j]
    ADD $4, R11
    SUB $4, R10
    SUB $1, R9
    CBNZ R9, lpcenc_neon_tail_tap
    ASR R6, R4, R4                   // pred = acc >> shift (arithmetic)
    ADD $4, R5, R10
    MOVW (R10), R12                  // samples[i]
    SUBW R4, R12, R12                // - pred
    MOVW.P R12, 4(R0)
    ADD $4, R5                       // winBase += 1 sample
    SUB $1, R8
    CBNZ R8, lpcenc_neon_tail_out

lpcenc_neon_done:
    RET

// func lpcRestoreNEON(out, residual *int32, n int, coeffs *[restoreScalarTaps]int64, rcoeffs *[maxLPCRestoreOrder]int32, groups int, shift uint)
// Quantized-LPC decode recurrence:
//
//	out[i] = residual[i] + int32((sum of coeffs[j]*out[i-1-j]) >> shift)
//
// One sample per iteration, see lpc_restore_simd.go. out and residual point at
// the first sample to restore, n >= 1 is the number of samples, and the
// 4 + 4*groups samples before out are already restored. coeffs holds the four
// newest taps. rcoeffs holds the older ones in groups of 4, newest group first and
// oldest tap first within a group, which is the order a load of 4 samples has.
// groups is 1..7. lpcRestoreSIMD sets all of this up.
//
// The four newest samples live in registers (see restoreScalarTaps).
//
// R0 = out, R1 = residual, R2 = end of out, R5 = groups, R6 = shift,
// R7..R10 = coeffs[0..3], R11..R14 = out[i-1]..out[i-4], V16..V22 = rcoeffs.
TEXT ·lpcRestoreNEON(SB), NOSPLIT, $0-56
    MOVD out+0(FP), R0
    MOVD residual+8(FP), R1
    MOVD n+16(FP), R2
    MOVD coeffs+24(FP), R3
    MOVD rcoeffs+32(FP), R4
    MOVD groups+40(FP), R5
    MOVD shift+48(FP), R6
    ADD R2<<2, R0, R2                // R2 = &out[n] (end sentinel)

    MOVD 0(R3), R7
    MOVD 8(R3), R8
    MOVD 16(R3), R9
    MOVD 24(R3), R10
    FMOVQ 0(R4), F16                 // group 1: taps 4..7
    FMOVQ 16(R4), F17                // group 2: taps 8..11
    FMOVQ 32(R4), F18                // group 3: taps 12..15
    FMOVQ 48(R4), F19                // group 4: taps 16..19
    FMOVQ 64(R4), F20                // group 5: taps 20..23
    FMOVQ 80(R4), F21                // group 6: taps 24..27
    FMOVQ 96(R4), F22                // group 7: taps 28..31
    MOVW -4(R0), R11                 // out[i-1]
    MOVW -8(R0), R12                 // out[i-2]
    MOVW -12(R0), R13                // out[i-3]
    MOVW -16(R0), R14                // out[i-4]

lpcdec_neon_loop:
    FMOVQ -32(R0), F0                // out[i-8..i-5]
    VSMULL  V0.S2, V16.S2, V1.D2     // V1 = sum of the vector taps (int64x2)
    VSMLAL2 V0.S4, V16.S4, V1.D2
    CMP $1, R5
    BEQ lpcdec_neon_reduce
    FMOVQ -48(R0), F0                // out[i-12..i-9]
    VSMLAL  V0.S2, V17.S2, V1.D2
    VSMLAL2 V0.S4, V17.S4, V1.D2
    CMP $2, R5
    BEQ lpcdec_neon_reduce
    FMOVQ -64(R0), F0                // out[i-16..i-13]
    VSMLAL  V0.S2, V18.S2, V1.D2
    VSMLAL2 V0.S4, V18.S4, V1.D2
    CMP $3, R5
    BEQ lpcdec_neon_reduce
    FMOVQ -80(R0), F0                // out[i-20..i-17]
    VSMLAL  V0.S2, V19.S2, V1.D2
    VSMLAL2 V0.S4, V19.S4, V1.D2
    CMP $4, R5
    BEQ lpcdec_neon_reduce
    FMOVQ -96(R0), F0                // out[i-24..i-21]
    VSMLAL  V0.S2, V20.S2, V1.D2
    VSMLAL2 V0.S4, V20.S4, V1.D2
    CMP $5, R5
    BEQ lpcdec_neon_reduce
    FMOVQ -112(R0), F0               // out[i-28..i-25]
    VSMLAL  V0.S2, V21.S2, V1.D2
    VSMLAL2 V0.S4, V21.S4, V1.D2
    CMP $6, R5
    BEQ lpcdec_neon_reduce
    FMOVQ -128(R0), F0               // out[i-32..i-29]
    VSMLAL  V0.S2, V22.S2, V1.D2
    VSMLAL2 V0.S4, V22.S4, V1.D2
lpcdec_neon_reduce:
    VADDP V1.D2, V1.D2, V1.D2
    FMOVD F1, R15                    // R15 = sum, scalar taps still to come
    SMADDL R10, R15, R14, R15        // + coeffs[3]*out[i-4]
    SMADDL R9, R15, R13, R15         // + coeffs[2]*out[i-3]
    SMADDL R8, R15, R12, R15         // + coeffs[1]*out[i-2]
    SMADDL R7, R15, R11, R15         // + coeffs[0]*out[i-1], last: it waits for the previous sample
    ASR R6, R15, R15                 // pred = sum >> shift (arithmetic)
    MOVW.P 4(R1), R16                // residual[i], read before the store
    MOVD R13, R14
    MOVD R12, R13
    MOVD R11, R12
    ADDW R15, R16, R11               // low 32 bits, all SMADDL reads of it
    MOVW.P R11, 4(R0)                // out[i]
    CMP R2, R0
    BLO lpcdec_neon_loop
    RET

// func zigzagSumMaxNEON(res []int32) (sum uint64, maxU uint32)
// Sum and unsigned maximum of the zigzag fold u = (r<<1) ^ (r>>31) over res.
// CMLT against zero gives r>>31. UADALP adds adjacent 32-bit lanes into 64-bit
// ones, so the sum cannot wrap; UMAX keeps the maximum. UADALP has no Go
// assembler mnemonic, so it is a hand-encoded WORD (comment cross-checked by
// asm_check_test.go). The (n mod 4) trailing residuals take a scalar tail. Works
// for any length, 0 included.
TEXT ·zigzagSumMaxNEON(SB), NOSPLIT, $0-36
    MOVD res_base+0(FP), R1
    MOVD res_len+8(FP), R2
    VEOR V16.B16, V16.B16, V16.B16   // V16, V17 = sum
    VEOR V17.B16, V17.B16, V17.B16
    VEOR V18.B16, V18.B16, V18.B16   // V18, V19 = max
    VEOR V19.B16, V19.B16, V19.B16
    LSR  $3, R2, R4                  // R4 = full 8-element blocks
    CBZ  R4, zzsm_neon_four
zzsm_neon_loop:
    VLD1.P 32(R1), [V0.S4, V1.S4]
    VADD  V0.S4, V0.S4, V2.S4        // r << 1
    VADD  V1.S4, V1.S4, V3.S4
    VCMLT $0, V0.S4, V4.S4           // r >> 31
    VCMLT $0, V1.S4, V5.S4
    VEOR  V4.B16, V2.B16, V0.B16     // u
    VEOR  V5.B16, V3.B16, V1.B16
    WORD  $0x6EA06810                // UADALP V16.2D, V0.4S
    WORD  $0x6EA06831                // UADALP V17.2D, V1.4S
    VUMAX V0.S4, V18.S4, V18.S4
    VUMAX V1.S4, V19.S4, V19.S4
    SUB   $1, R4
    CBNZ  R4, zzsm_neon_loop

zzsm_neon_four:
    TBZ   $2, R2, zzsm_neon_fold
    VLD1.P 16(R1), [V0.S4]
    VADD  V0.S4, V0.S4, V2.S4
    VCMLT $0, V0.S4, V4.S4
    VEOR  V4.B16, V2.B16, V0.B16
    WORD  $0x6EA06810                // UADALP V16.2D, V0.4S
    VUMAX V0.S4, V18.S4, V18.S4

zzsm_neon_fold:
    VADD   V17.D2, V16.D2, V16.D2
    VADDP  V16.D2, V16.D2, V0.D2
    FMOVD  F0, R5                    // R5 = sum
    VUMAX  V19.S4, V18.S4, V18.S4
    VUMAXV V18.S4, V1
    FMOVS  F1, R6                    // R6 = max
    AND    $3, R2
    CBZ    R2, zzsm_neon_done
zzsm_neon_tail:
    MOVW.P 4(R1), R7
    LSLW   $1, R7, R8
    EORW   R7->31, R8, R8            // u, zero-extended to 64 bits
    ADD    R8, R5
    CMPW   R6, R8
    CSEL   HI, R8, R6, R6            // unsigned max
    SUB    $1, R2
    CBNZ   R2, zzsm_neon_tail

zzsm_neon_done:
    MOVD R5, sum+24(FP)
    MOVW R6, maxU+32(FP)
    RET

// func riceSums8NEON(sums *[8]uint64, res []int32, kLo uint)
// Eight adjacent columns of the Rice cost table, sums[j] = sum of
// zigzag(res[i]) >> (kLo+j). Each column adds up in the four 32-bit lanes of one
// register (V16..V23), so every column total must be below 2^32; RiceSums8 checks
// that. USHL by a negative count is the right shift by kLo; USRA shifts and adds
// in one instruction. The trailing (n mod 8) residuals go through one block of 4
// and then one at a time: a single-lane load clears the other three lanes. Works
// for any length, 0 included.
TEXT ·riceSums8NEON(SB), NOSPLIT, $0-40
    MOVD sums+0(FP), R0
    MOVD res_base+8(FP), R1
    MOVD res_len+16(FP), R2
    MOVD kLo+32(FP), R3
    NEG  R3, R3
    VDUP R3, V31.S4                  // -kLo
    VEOR V16.B16, V16.B16, V16.B16
    VEOR V17.B16, V17.B16, V17.B16
    VEOR V18.B16, V18.B16, V18.B16
    VEOR V19.B16, V19.B16, V19.B16
    VEOR V20.B16, V20.B16, V20.B16
    VEOR V21.B16, V21.B16, V21.B16
    VEOR V22.B16, V22.B16, V22.B16
    VEOR V23.B16, V23.B16, V23.B16
    LSR  $3, R2, R4                  // R4 = full 8-element blocks
    AND  $7, R2                      // R2 = trailing residuals
    CBZ  R4, rice8_neon_tail
rice8_neon_loop:
    VLD1.P 32(R1), [V0.S4, V1.S4]
    VADD  V0.S4, V0.S4, V2.S4        // r << 1
    VADD  V1.S4, V1.S4, V3.S4
    VCMLT $0, V0.S4, V4.S4           // r >> 31
    VCMLT $0, V1.S4, V5.S4
    VEOR  V4.B16, V2.B16, V0.B16     // zigzag
    VEOR  V5.B16, V3.B16, V1.B16
    VUSHL V31.S4, V0.S4, V0.S4       // u = zigzag >> kLo
    VUSHL V31.S4, V1.S4, V1.S4
    VADD  V0.S4, V16.S4, V16.S4
    VADD  V1.S4, V16.S4, V16.S4
    VUSRA $1, V0.S4, V17.S4
    VUSRA $1, V1.S4, V17.S4
    VUSRA $2, V0.S4, V18.S4
    VUSRA $2, V1.S4, V18.S4
    VUSRA $3, V0.S4, V19.S4
    VUSRA $3, V1.S4, V19.S4
    VUSRA $4, V0.S4, V20.S4
    VUSRA $4, V1.S4, V20.S4
    VUSRA $5, V0.S4, V21.S4
    VUSRA $5, V1.S4, V21.S4
    VUSRA $6, V0.S4, V22.S4
    VUSRA $6, V1.S4, V22.S4
    VUSRA $7, V0.S4, V23.S4
    VUSRA $7, V1.S4, V23.S4
    SUB   $1, R4
    CBNZ  R4, rice8_neon_loop

rice8_neon_tail:
    CBZ   R2, rice8_neon_fold
    CMP   $4, R2
    BLT   rice8_neon_one
    VLD1.P 16(R1), [V0.S4]
    SUB   $4, R2
    B     rice8_neon_block
rice8_neon_one:
    FMOVS.P 4(R1), F0
    SUB   $1, R2
rice8_neon_block:
    VADD  V0.S4, V0.S4, V2.S4
    VCMLT $0, V0.S4, V4.S4
    VEOR  V4.B16, V2.B16, V0.B16
    VUSHL V31.S4, V0.S4, V0.S4
    VADD  V0.S4, V16.S4, V16.S4
    VUSRA $1, V0.S4, V17.S4
    VUSRA $2, V0.S4, V18.S4
    VUSRA $3, V0.S4, V19.S4
    VUSRA $4, V0.S4, V20.S4
    VUSRA $5, V0.S4, V21.S4
    VUSRA $6, V0.S4, V22.S4
    VUSRA $7, V0.S4, V23.S4
    B     rice8_neon_tail

    // Add up the four lanes of each column and widen the totals.
rice8_neon_fold:
    VADDP V17.S4, V16.S4, V16.S4
    VADDP V19.S4, V18.S4, V17.S4
    VADDP V21.S4, V20.S4, V18.S4
    VADDP V23.S4, V22.S4, V19.S4
    VADDP V17.S4, V16.S4, V16.S4     // columns 0..3
    VADDP V19.S4, V18.S4, V17.S4     // columns 4..7
    VUSHLL  $0, V16.S2, V0.D2
    VUSHLL2 $0, V16.S4, V1.D2
    VUSHLL  $0, V17.S2, V2.D2
    VUSHLL2 $0, V17.S4, V3.D2
    VST1 [V0.D2, V1.D2, V2.D2, V3.D2], (R0)
    RET

// func fixedAbsSums32NEON(src []int32, sums *[5]uint64) (orAbs uint32)
// Absolute sums of the finite differences of orders 0..4 over src[4:], in 32-bit
// lanes. src[0..3] is only read as history; FixedAbsSums adds those samples, the
// tail, and the check on orAbs. len(src)-4 must be a multiple of 4 and at least 4.
//
// orAbs is the largest lane of the OR of |src[i]| for i >= 4, so it is at least
// 1<<25 exactly when some such |src[i]| is. Below that bound no difference
// leaves int32: a 4th difference is at most 16*(2^25-1). UADALP then adds the
// magnitudes into 64-bit lanes. |MinInt32| is 2^31 unsigned.
//
// The body reads five overlapping windows (at byte offsets 0,-4,-8,-12,-16 around
// &src[i]) and differences them in a triangular cascade, one order per level.
// UADALP is a hand-encoded WORD, see zigzagSumMaxNEON.
TEXT ·fixedAbsSums32NEON(SB), NOSPLIT, $0-36
    MOVD src_base+0(FP), R0
    MOVD src_len+8(FP), R2
    MOVD sums+24(FP), R3
    SUB  $4, R2
    LSR  $2, R2                      // R2 = 4-element blocks
    ADD  $16, R0                     // R0 = &src[4]
    VEOR V16.B16, V16.B16, V16.B16   // V16..V20 = int64x2 totals of orders 0..4
    VEOR V17.B16, V17.B16, V17.B16
    VEOR V18.B16, V18.B16, V18.B16
    VEOR V19.B16, V19.B16, V19.B16
    VEOR V20.B16, V20.B16, V20.B16
    VEOR V22.B16, V22.B16, V22.B16   // OR of the magnitudes
fas32_neon_loop:
    FMOVQ -16(R0), F4
    FMOVQ -12(R0), F3
    FMOVQ -8(R0), F2
    FMOVQ -4(R0), F1
    FMOVQ.P 16(R0), F0
    VABS V0.S4, V5.S4                // |e0|
    VORR V5.B16, V22.B16, V22.B16
    WORD $0x6EA068B0                 // UADALP V16.2D, V5.4S
    VSUB V1.S4, V0.S4, V0.S4
    VSUB V2.S4, V1.S4, V1.S4
    VSUB V3.S4, V2.S4, V2.S4
    VSUB V4.S4, V3.S4, V3.S4
    VABS V0.S4, V5.S4                // |e1|
    WORD $0x6EA068B1                 // UADALP V17.2D, V5.4S
    VSUB V1.S4, V0.S4, V0.S4
    VSUB V2.S4, V1.S4, V1.S4
    VSUB V3.S4, V2.S4, V2.S4
    VABS V0.S4, V5.S4                // |e2|
    WORD $0x6EA068B2                 // UADALP V18.2D, V5.4S
    VSUB V1.S4, V0.S4, V0.S4
    VSUB V2.S4, V1.S4, V1.S4
    VABS V0.S4, V5.S4                // |e3|
    WORD $0x6EA068B3                 // UADALP V19.2D, V5.4S
    VSUB V1.S4, V0.S4, V0.S4
    VABS V0.S4, V5.S4                // |e4|
    WORD $0x6EA068B4                 // UADALP V20.2D, V5.4S
    SUB  $1, R2
    CBNZ R2, fas32_neon_loop

    VADDP V17.D2, V16.D2, V0.D2      // orders 0 and 1
    VADDP V19.D2, V18.D2, V1.D2      // orders 2 and 3
    VADDP V20.D2, V20.D2, V2.D2      // order 4
    VST1.P [V0.D2, V1.D2], 32(R3)
    FMOVD F2, (R3)
    VUMAXV V22.S4, V0
    FMOVS F0, R4
    MOVW R4, orAbs+32(FP)
    RET

// func minMaxNEON(res []int32) (minVal, maxVal int32)
// Signed int32 min and max over res in one pass. The dispatch gates len(res) >=
// 4, so at least one full 4-element (.4S) block exists: the min and max
// accumulators start from block 0 and fold the remaining full blocks with
// SMIN/SMAX, then SMINV/SMAXV reduce each accumulator across its 4 lanes to a
// scalar and a scalar tail folds the (n mod 4) remainder. SMIN/SMAX/SMINV/SMAXV
// have no Go assembler mnemonic, so they are hand-encoded WORD directives (the
// trailing comment is the decoded form, cross-checked by asmcheck_test.go).
// Every compare is signed, matching minMaxGo exactly.
TEXT ·minMaxNEON(SB), NOSPLIT, $0-32
    MOVD res_base+0(FP), R2
    MOVD res_len+8(FP), R3
    LSR  $2, R3, R4                  // R4 = full 4-element blocks (>=1)
    VLD1 (R2), [V0.S4]               // V0 = block 0 (min acc), no advance
    VLD1.P 16(R2), [V1.S4]           // V1 = block 0 (max acc), advance to block 1
    SUB  $1, R4                      // blocks remaining after block 0
    CBZ  R4, mm_neon_reduce          // single block: accumulators hold it; R2 at tail
mm_neon_loop:
    VLD1.P 16(R2), [V2.S4]           // load block + advance
    WORD $0x4EA26C00                 // SMIN V0.4S, V0.4S, V2.4S
    WORD $0x4EA26421                 // SMAX V1.4S, V1.4S, V2.4S
    SUB  $1, R4
    CBNZ R4, mm_neon_loop

mm_neon_reduce:
    WORD $0x4EB1A803                 // SMINV S3, V0.4S
    WORD $0x4EB0A824                 // SMAXV S4, V1.4S
    FMOVS F3, R5                     // R5 = running min (low 32 = int32)
    FMOVS F4, R6                     // R6 = running max (low 32 = int32)

    // scalar tail: (n mod 4) residuals (R2 already at &res[fullBlocks*4])
    AND  $3, R3, R4
    CBZ  R4, mm_neon_done
mm_neon_tail:
    MOVW.P 4(R2), R7                 // r (sign-extended; low 32 = int32)
    CMPW R5, R7                      // (R7 - R5), signed 32-bit
    CSEL LT, R7, R5, R5             // R5 = min(r, R5)
    CMPW R6, R7
    CSEL GT, R7, R6, R6             // R6 = max(r, R6)
    SUB  $1, R4
    CBNZ R4, mm_neon_tail

mm_neon_done:
    MOVW R5, minVal+24(FP)
    MOVW R6, maxVal+28(FP)
    RET
