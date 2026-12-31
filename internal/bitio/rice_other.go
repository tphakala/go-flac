//go:build !amd64 && !arm64 && !arm

package bitio

const hasRiceWriteKernel = false

func readRice32(dst []int32, buf []byte, k uint, acc uint64, nbits uint) (n, pos int, accOut uint64, nbitsOut uint, high uint64) {
	return readRiceGo(dst, buf, k, acc, nbits)
}

// writeRice32 is never called: hasRiceWriteKernel is false.
func writeRice32(_ []int32, _ []byte, _ uint, pend uint64, npend uint) (n, pos int, pendOut uint64, npendOut uint) {
	return 0, 0, pend, npend
}
