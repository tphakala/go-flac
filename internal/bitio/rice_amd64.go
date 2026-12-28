package bitio

import "github.com/tphakala/simd/cpu"

// hasRiceReadKernel and hasRiceWriteKernel gate the kernels in rice_amd64.s. Both shift with
// BMI2 instructions on top of AVX2. The read kernel also counts zeros with LZCNT, which a CPU
// without it runs as BSR: a wrong result, not a fault.
var (
	hasRiceReadKernel  = cpu.X86.AVX2 && cpu.X86.BMI2 && cpu.X86.LZCNT
	hasRiceWriteKernel = cpu.X86.AVX2 && cpu.X86.BMI2
)

func readRice32(dst []int32, buf []byte, k uint, acc uint64, nbits uint) (n, pos int, accOut uint64, nbitsOut uint, high uint64) {
	if hasRiceReadKernel {
		return readRice32AVX2(dst, buf, k, acc, nbits)
	}
	return readRiceGo(dst, buf, k, acc, nbits)
}

// readRice32AVX2 is readRice32, described at readRiceGo, with AVX2, BMI2 and LZCNT.
//
//go:noescape
func readRice32AVX2(dst []int32, buf []byte, k uint, acc uint64, nbits uint) (n, pos int, accOut uint64, nbitsOut uint, high uint64)

func writeRice32(res []int32, buf []byte, k uint, pend uint64, npend uint) (n, pos int, pendOut uint64, npendOut uint) {
	return writeRice32AVX2(res, buf, k, pend, npend)
}

// writeRice32AVX2 is writeRice32, described at writeRiceBlocks, with AVX2 and BMI2.
//
//go:noescape
func writeRice32AVX2(res []int32, buf []byte, k uint, pend uint64, npend uint) (n, pos int, pendOut uint64, npendOut uint)
