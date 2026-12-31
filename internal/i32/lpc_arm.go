//go:build arm

package i32

import "unsafe"

//go:noescape
func lpcRestoreAsm(out, res, coeffs unsafe.Pointer, n, order int, shift uint32)

// lpcRestoreI32 dispatches to lpcRestoreAsm (baseline ARMv3M+ MULAL/SMLAL, so
// no runtime CPU feature gate is needed). FLAC uses shifts in 0..15; shifts >= 32
// fall back to lpcRestoreGo to keep the assembly shift sequence simple.
func lpcRestoreI32(out, residual, coeffs []int32, shift uint) {
	order := len(coeffs)
	n := len(out)
	if order == 0 || shift >= 32 {
		lpcRestoreGo(out, residual, coeffs, shift)
		return
	}
	w := min(order, n)
	copy(out[:w], residual[:w])
	if n <= order {
		return
	}
	// lpcRestoreAsm reads out[i-1-j] and residual[i] for i in [order, n) and coeffs[0:order].
	_ = residual[n-1]
	lpcRestoreAsm(
		unsafe.Pointer(&out[0]),
		unsafe.Pointer(&residual[0]),
		unsafe.Pointer(&coeffs[0]),
		n,
		order,
		uint32(shift),
	)
}
