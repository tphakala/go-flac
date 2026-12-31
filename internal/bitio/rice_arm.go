//go:build arm

package bitio

const hasRiceWriteKernel = false

// readRice32 dispatches to readRice32ARM (ARMv5+ CLZ, present on all GOARM=5/6/7
// targets). Any symbol longer than 32 bits returns early so ReadRice's general
// path decodes it.
func readRice32(dst []int32, buf []byte, k uint, acc uint64, nbits uint) (n, pos int, accOut uint64, nbitsOut uint, high uint64) {
	if len(dst) == 0 || len(buf) < 8 || k > 30 || nbits > 63 {
		return 0, 0, acc, nbits, 0
	}
	return readRice32ARM(dst, buf, k, acc, nbits)
}

//go:noescape
func readRice32ARM(dst []int32, buf []byte, k uint, acc uint64, nbits uint) (n, pos int, accOut uint64, nbitsOut uint, high uint64)

// writeRice32 is never called: hasRiceWriteKernel is false.
func writeRice32(_ []int32, _ []byte, _ uint, pend uint64, npend uint) (n, pos int, pendOut uint64, npendOut uint) {
	return 0, 0, pend, npend
}
