// Package i32 provides SIMD-accelerated operations on int32 slices that back
// go-flac's integer hot loops (Rice cost search, fixed predictors, quantized
// LPC, stereo decorrelation) where the per-sample work is integer arithmetic
// rather than floating-point math.
//
// These kernels were originally developed in github.com/tphakala/simd (the i32
// package) and are vendored here so the codec can evolve them without a cross-repo
// release round-trip. The LPC residual kernels (see lpcResidualEncodeI32), the
// LPC restore kernels (see lpc_restore_simd.go) and the Rice and absolute-sum kernels
// (see rice.go and fixed_simd.go) were written here instead.
// 16- and 24-bit stereo output is not packed here: pcm calls simd's kernels for it.
// Feature detection still rides on github.com/tphakala/simd/cpu.
//
// All functions automatically select the optimal implementation based on
// runtime CPU feature detection and fall back to a pure-Go implementation on
// unsupported architectures.
//
// Thread Safety: All functions are safe for concurrent use.
// Memory: All functions are zero-allocation (no heap allocations).
package i32
