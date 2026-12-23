//go:build amd64

package bitio

import (
	"testing"

	"github.com/tphakala/simd/cpu"
)

// TestRiceKernelGates pins the CPU features the kernel is dispatched on: a kernel that runs
// without one of them dies with SIGILL. Every CPU in CI has both, so only the run that masks
// BMI2 can see a gate that stopped testing for it.
func TestRiceKernelGates(t *testing.T) {
	if want := cpu.X86.AVX2 && cpu.X86.BMI2; hasRiceWriteKernel != want {
		t.Errorf("hasRiceWriteKernel = %v, want %v", hasRiceWriteKernel, want)
	}
}
