package bitio

import "github.com/tphakala/simd/cpu"

// hasRiceReadKernel and hasRiceWriteKernel gate the kernels in rice_arm64.s. The read
// kernel uses only integer instructions that every arm64 CPU has. It hangs on NEON all the
// same, so that SIMD_DISABLE turns it off.
var (
	hasRiceReadKernel  = cpu.ARM64.NEON
	hasRiceWriteKernel = cpu.ARM64.NEON
)

func readRice32(dst []int32, buf []byte, k uint, acc uint64, nbits uint) (n, pos int, accOut uint64, nbitsOut uint, high uint64) {
	if hasRiceReadKernel {
		return readRice32ARM64(dst, buf, k, acc, nbits)
	}
	return readRiceGo(dst, buf, k, acc, nbits)
}

// readRice32ARM64 is readRice32, described at readRiceGo, in integer code.
//
//go:noescape
func readRice32ARM64(dst []int32, buf []byte, k uint, acc uint64, nbits uint) (n, pos int, accOut uint64, nbitsOut uint, high uint64)

func writeRice32(res []int32, buf []byte, k uint, pend uint64, npend uint) (n, pos int, pendOut uint64, npendOut uint) {
	return writeRice32NEON(res, buf, k, pend, npend)
}

// writeRice32NEON is writeRice32, described at writeRiceBlocks, with NEON.
//
//go:noescape
func writeRice32NEON(res []int32, buf []byte, k uint, pend uint64, npend uint) (n, pos int, pendOut uint64, npendOut uint)
