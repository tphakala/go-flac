package i32

import (
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/tphakala/simd/asmcheck"
)

// Static checks over this package's assembly. They read the source files, so they
// run on every architecture and need no CPU feature.

// asmSuffixes are the only names an assembly file in this package may carry. The
// checks below select their files by suffix, so a file named otherwise (say
// rice_avx2.s behind a build tag) would escape all of them.
var asmSuffixes = []string{"_amd64.s", "_arm64.s"}

// asmSources returns the contents of this package's assembly files that end in
// suffix, keyed by file name, and fails when there is none.
func asmSources(t *testing.T, suffix string) map[string]string {
	t.Helper()
	files, err := filepath.Glob("*" + suffix)
	if err != nil {
		t.Fatal(err)
	}
	if len(files) == 0 {
		t.Fatalf("no *%s file found in the package", suffix)
	}
	out := make(map[string]string, len(files))
	for _, f := range files {
		src, err := os.ReadFile(f)
		if err != nil {
			t.Fatal(err)
		}
		out[f] = string(src)
	}
	return out
}

// TestAsmFileNames keeps every assembly file within reach of the suffix-selected
// checks below.
func TestAsmFileNames(t *testing.T) {
	files, err := filepath.Glob("*.s")
	if err != nil {
		t.Fatal(err)
	}
	for _, f := range files {
		if !slices.ContainsFunc(asmSuffixes, func(s string) bool { return strings.HasSuffix(f, s) }) {
			t.Errorf("%s: assembly file name must end in one of %v", f, asmSuffixes)
		}
	}
}

// TestAsmWordEncodings decodes every WORD $0x... directive in the arm64 assembly
// and checks it against the instruction its comment names. A WORD without a
// comment, or one the disassembler cannot decode, fails. Not parallel: asmcheck's
// decoder writes package state without synchronization.
func TestAsmWordEncodings(t *testing.T) {
	for file, src := range asmSources(t, "_arm64.s") {
		for _, d := range asmcheck.ScanSource(src) {
			if d.Source == asmcheck.NoComment {
				t.Errorf("%s:%d  0x%08X  has no comment naming its instruction", file, d.Line, d.Hex)
				continue
			}
			decoded, err := asmcheck.Decode(d.Hex)
			if err != nil {
				t.Errorf("%s:%d  0x%08X  claims=%q  undecodable: %v", file, d.Line, d.Hex, d.Comment, err)
				continue
			}
			if res := asmcheck.VerifyDecoded(decoded, d.Comment); res.Status != asmcheck.Match {
				t.Errorf("%s:%d  0x%08X  claims=%q  decodes=%q", file, d.Line, d.Hex, res.Claimed, res.Decoded)
			}
		}
	}
}

// TestAmd64KernelISALevel rejects an AVX2 or AVX-512 instruction in an amd64
// kernel not named for it, and a V-prefixed instruction or YMM/ZMM operand in one
// whose name does not contain AVX. asmcheck has no class for BMI, so it does not
// see that lpcRestoreAVX2 also needs BMI2; TestLPCRestoreSIMD_GateFeatures covers
// that gate. asmcheck does not expand macros here, so a kernel's ISA-defining
// instructions must stay outside them.
func TestAmd64KernelISALevel(t *testing.T) {
	for file, src := range asmSources(t, "_amd64.s") {
		kernels := asmcheck.ScanX86Source(src)
		if len(kernels) == 0 {
			t.Errorf("%s: no TEXT symbol found", file)
		}
		for _, k := range kernels {
			if want := asmcheck.DeclaredX86Level(k.Name); k.Level > want {
				t.Errorf("%s:%d  %s needs %v, its name declares %v: %v", file, k.Line, k.Name, k.Level, want, k.Uses)
			}
			if !strings.Contains(k.Name, "AVX") && k.NeedsAVX() {
				t.Errorf("%s:%d  %s is not named for AVX but line %d needs it: %s", file, k.Line, k.Name, k.AVX.Line, k.AVX.Text)
			}
		}
	}
}

// TestAsmGoroutineRegister rejects any operand use of the register that holds
// the current goroutine g (R14 on amd64, R28 on arm64). Writing it corrupts g, a
// crash that stays latent until the function gains a CALL into the runtime or a
// stack map. Not parallel, for the reason given at TestAsmWordEncodings.
func TestAsmGoroutineRegister(t *testing.T) {
	for _, suffix := range asmSuffixes {
		goarch := strings.TrimSuffix(strings.TrimPrefix(suffix, "_"), ".s")
		for file, src := range asmSources(t, suffix) {
			uses, err := asmcheck.GoroutineRegisterUses(goarch, src)
			if err != nil {
				t.Errorf("%s: %v", file, err)
				continue
			}
			for _, u := range uses {
				t.Errorf("%s:%d  uses the goroutine register: %s", file, u.Line, u.Text)
			}
		}
	}
}

// legacyMOVQKernels are the kernels that still move between XMM and general
// registers with the legacy-encoded MOVQ while the YMM upper halves are dirty.
// Their results are correct; on some cores each such MOVQ costs a state transition
// or a false dependency. TestAmd64KernelUpperState excuses only that finding in
// them, and fails once a kernel listed here no longer has it.
var legacyMOVQKernels = []string{
	"fixedAbsSumsAVX2",
	"lpcResidualEncodeAVX2",
	"minMaxAVX2",
	"riceSumsAVX2",
	"riceSumsHighAVX2",
	"zigzagSumAVX2",
}

// TestAmd64KernelUpperState rejects a legacy-encoded SSE instruction, or a RET,
// reached while the YMM/ZMM upper halves may be dirty in an amd64 kernel; on many
// x86 parts either one costs a state transition or a false dependency on every
// vector register. The scanner fails closed: what it does not model is an error.
func TestAmd64KernelUpperState(t *testing.T) {
	excused := map[string]bool{}
	for file, src := range asmSources(t, "_amd64.s") {
		kernels, err := asmcheck.ScanX86UpperState(src)
		if err != nil {
			t.Errorf("%s: %v", file, err)
			continue
		}
		if len(kernels) == 0 {
			t.Errorf("%s: no TEXT symbol found", file)
		}
		for _, k := range kernels {
			for _, is := range k.Issues {
				if is.Kind == asmcheck.X86LegacyWhileDirty && strings.HasPrefix(is.Text, "MOVQ ") &&
					slices.Contains(legacyMOVQKernels, k.Name) {
					excused[k.Name] = true
					continue
				}
				t.Errorf("%s:%d  %s: %s  <- %s", file, is.Line, k.Name, is.Text, is.Reason)
			}
		}
	}
	for _, name := range legacyMOVQKernels {
		if !excused[name] {
			t.Errorf("%s has no legacy MOVQ finding, remove it from legacyMOVQKernels", name)
		}
	}
}
