//go:build amd64 || arm64

package bitio

import (
	"bytes"
	"testing"
)

// TestRiceDispatch checks that ReadRice and WriteRice each run a kernel with their own CPU
// gate on and only Go with it off. The results are the same, so it goes by what each leaves
// behind: the number of bytes a reader has loaded, and the bits in the register of a writer.
func TestRiceDispatch(t *testing.T) {
	if !hasRiceReadKernel || !hasRiceWriteKernel {
		t.Skip("no kernels for this CPU")
	}
	t.Cleanup(func() { hasRiceReadKernel, hasRiceWriteKernel = true, true })
	buf, res := bytes.Repeat([]byte{0xFF}, 64), make([]int32, 8)
	_, goPos, _, _, _ := readRiceGo(res, buf, 0, 0, 0)
	inGo := Writer{buf: make([]byte, 0, 64)}
	writeRiceGo(&inGo, res, 3)
	for _, gate := range []bool{true, false} {
		hasRiceReadKernel, hasRiceWriteKernel = gate, !gate
		r := Reader{buf: buf, w: len(buf)}
		if _, err := ReadRice(&r, res, 0); err != nil || (r.r == goPos) == gate {
			t.Errorf("read gate %v: ReadRice loaded %d bytes, the Go loop %d (error %v)", gate, r.r, goPos, err)
		}
		w := Writer{buf: make([]byte, 0, 64)} // room for the kernel
		WriteRice(&w, res, 3)
		if (w.nbit == inGo.nbit) != gate {
			t.Errorf("write gate %v: WriteRice left %d bits, the Go loop %d", !gate, w.nbit, inGo.nbit)
		}
	}
}
