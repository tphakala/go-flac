package bitio

import "github.com/tphakala/simd/cpu"

// hasRiceWriteKernel gates writeRice32AVX2, which shifts with SHLXQ and so needs BMI2 on
// top of AVX2.
var hasRiceWriteKernel = cpu.X86.AVX2 && cpu.X86.BMI2

func readRice32(dst []int32, buf []byte, k uint, acc uint64, nbits uint) (n, pos int, accOut uint64, nbitsOut uint, high uint64) {
	return readRiceGo(dst, buf, k, acc, nbits)
}

func writeRice32(res []int32, buf []byte, k uint, pend uint64, npend uint) (n, pos int, pendOut uint64, npendOut uint) {
	return writeRice32AVX2(res, buf, k, pend, npend)
}

// writeRice32AVX2 is writeRice32, described at writeRiceBlocks, with AVX2 and BMI2.
//
//go:noescape
func writeRice32AVX2(res []int32, buf []byte, k uint, pend uint64, npend uint) (n, pos int, pendOut uint64, npendOut uint)
