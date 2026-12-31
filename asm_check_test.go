package flac_test

import (
	"io/fs"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/tphakala/simd/asmcheck"
)

// Static checks over the assembly of every package in the module. They read the source
// files, so they run on every architecture and need no CPU feature.

// asmArchs are the only architectures an assembly file may be named for. The checks below
// select their files by the suffix _GOARCH.s, so a file named otherwise (say rice_avx2.s
// behind a build tag) would escape all of them.
var asmArchs = []string{"amd64", "arm64"}

// allowedAsmArchs lists all architectures permitted for *_GOARCH.s files.
// Baseline 32-bit arm assembly uses only ARMv5+ instructions (CLZ) and needs no
// runtime CPU feature gate on GOARM=5/6/7.
var allowedAsmArchs = []string{"amd64", "arm64", "arm"}

// asmFiles returns the path of every assembly file in the module. It leaves out what the
// go command leaves out of ./...: testdata, vendor, directories that start with a dot or
// an underscore, and other modules below this one.
func asmFiles(t *testing.T) []string {
	t.Helper()
	var files []string
	module := os.DirFS(".")
	err := fs.WalkDir(module, ".", func(path string, d fs.DirEntry, err error) error {
		if err != nil {
			return err
		}
		if d.IsDir() && path != "." {
			_, statErr := fs.Stat(module, path+"/go.mod")
			otherModule := statErr == nil
			if name := d.Name(); otherModule || name == "testdata" || name == "vendor" || name[0] == '.' || name[0] == '_' {
				return fs.SkipDir
			}
		}
		if strings.HasSuffix(path, ".s") {
			files = append(files, path)
		}
		return nil
	})
	if err != nil {
		t.Fatal(err)
	}
	return files
}

// asmSources returns the contents of the assembly files for goarch, keyed by path, and
// fails when there is none.
func asmSources(t *testing.T, goarch string) map[string]string {
	t.Helper()
	suffix := "_" + goarch + ".s"
	out := make(map[string]string)
	for _, f := range asmFiles(t) {
		if !strings.HasSuffix(f, suffix) {
			continue
		}
		src, err := os.ReadFile(f)
		if err != nil {
			t.Fatal(err)
		}
		out[f] = string(src)
	}
	if len(out) == 0 {
		t.Fatalf("no *%s file found in the module", suffix)
	}
	return out
}

// TestAsmFileNames keeps every assembly file within reach of the suffix-selected
// checks below.
func TestAsmFileNames(t *testing.T) {
	for _, f := range asmFiles(t) {
		if !slices.ContainsFunc(allowedAsmArchs, func(goarch string) bool { return strings.HasSuffix(f, "_"+goarch+".s") }) {
			t.Errorf("%s: assembly file name must end in _GOARCH.s, for one of %v", f, allowedAsmArchs)
		}
	}
}

// TestAsmWordEncodings decodes every WORD $0x... directive in the arm64 assembly
// and checks it against the instruction its comment names. A WORD without a
// comment, or one the disassembler cannot decode, fails. Not parallel: asmcheck's
// decoder writes package state without synchronization.
func TestAsmWordEncodings(t *testing.T) {
	for file, src := range asmSources(t, "arm64") {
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
// whose name does not contain AVX. It has no class for BMI2 and LZCNT;
// TestKernelDispatch sees those. asmcheck does not expand macros here, so a
// kernel's ISA-defining instructions must stay outside them.
func TestAmd64KernelISALevel(t *testing.T) {
	for file, src := range asmSources(t, "amd64") {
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
// the current goroutine g (R14 on amd64, R28 on arm64, R10 on arm). Writing it
// corrupts g, a crash that stays latent until the function gains a CALL into the
// runtime or a stack map. Not parallel, for the reason given at TestAsmWordEncodings.
func TestAsmGoroutineRegister(t *testing.T) {
	for _, goarch := range allowedAsmArchs {
		for file, src := range asmSources(t, goarch) {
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

// TestAmd64KernelUpperState rejects a legacy-encoded SSE instruction, or a RET,
// reached while the YMM/ZMM upper halves may be dirty in an amd64 kernel; on many
// x86 parts either one costs a state transition or a false dependency on every
// vector register. The scanner fails closed: what it does not model is an error.
func TestAmd64KernelUpperState(t *testing.T) {
	for file, src := range asmSources(t, "amd64") {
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
				t.Errorf("%s:%d  %s: %s  <- %s", file, is.Line, k.Name, is.Text, is.Reason)
			}
		}
	}
}

// TestKernelDispatch rejects a kernel that Go code can run on a CPU without a feature
// the kernel needs, and one that no Go code leads to. A parity test sees neither on a
// CPU that has the features: a kernel and the Go loop beside it give the same results.
func TestKernelDispatch(t *testing.T) {
	for _, goarch := range asmArchs {
		for file := range asmSources(t, goarch) {
			issues, err := asmcheck.CheckDispatch(filepath.Dir(file), "linux", goarch)
			if err != nil {
				t.Errorf("%s: %v", file, err)
			}
			for _, is := range issues {
				t.Errorf("%s: %s", is.Pos, is.Message)
			}
		}
	}
}
