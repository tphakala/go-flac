//go:build !amd64 && !arm64 && !arm

package i32

func lpcRestoreI32(out, residual, coeffs []int32, shift uint) {
	lpcRestoreGo(out, residual, coeffs, shift)
}
