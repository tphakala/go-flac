//go:build amd64

package bitio

import (
	"testing"

	"github.com/tphakala/simd/cpu"
)

// TestRiceKernelGates checks that the gates ask for no more than the kernels need, which would
// turn a kernel off on CPUs that can run it. It takes a CPU without the extra feature to see
// that. For a gate that asks for less, see TestKernelDispatch at the root of the module.
func TestRiceKernelGates(t *testing.T) {
	if want := cpu.X86.AVX2 && cpu.X86.BMI2; hasRiceWriteKernel != want {
		t.Errorf("hasRiceWriteKernel = %v, want %v", hasRiceWriteKernel, want)
	}
	if want := cpu.X86.AVX2 && cpu.X86.BMI2 && cpu.X86.LZCNT; hasRiceReadKernel != want {
		t.Errorf("hasRiceReadKernel = %v, want %v", hasRiceReadKernel, want)
	}
}
