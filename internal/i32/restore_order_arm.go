//go:build arm

package i32

// maxScalarRestoreOrder is 0 on 32-bit ARM because lpcRestoreI32 dispatches to
// lpcRestoreAsm (MULAL), which outperforms both the unrolled pure-Go scalar
// kernels (lpc_small.go) and lpcRestoreGo at every measured order.
// Measured from BenchmarkLPCRestoreOrder on an i.MX6SL Cortex-A9 (GOARM=7,
// ns per 1000 samples, lpcRestoreAsm / scalar / lpcRestoreGo):
//
//	order  1: 20468 /  32489 /  38748    order  6: 45839 / 140080 / 182776
//	order  2: 24870 /  55337 /  69485    order  8: 62092 / 174647 / 242343
//	order  3: 29056 /  74886 /  99804    order 10: 70513 / 221911 / 295891
//	order  4: 37455 / 139401 / 126764    order 12: 85237 /    -   / 348193
//
// Only Cortex-A9 GOARM=7 was measured; Cortex-A72 and GOARM=5/6 were not.
const maxScalarRestoreOrder = 0

// maxScalarRestoreOrderNarrow is the largest order LPCRestoreNarrow routes to int32
// code: the unrolled kernels through maxScalarKernelOrderNarrow and the generic
// loop lpcRestoreGoNarrow above them. The int32 sum is far cheaper than int64 on
// 32-bit registers. Tuned from BenchmarkLPCRestoreNarrowOrder on the same Raspberry
// Pi 4 (min of 10 runs, ns per 1000 samples, int64 LPCRestore / int32 code):
//
//	order  1:  8083 /  2821    order  9: 38175 / 10017    order 17: 66814 / 26395
//	order  2: 10078 /  3933    order 10: 43612 / 16085    order 18: 70355 / 27468
//	order  3: 17003 /  3945    order 11: 46622 / 16080    order 19: 73330 / 28533
//	order  4: 21642 /  3948    order 12: 49754 / 14404    order 20: 78398 / 29602
//	order  5: 23106 /  5058    order 13: 52868 / 22091    order 24: 91986 / 34386
//	order  6: 30423 /  5613    order 14: 56485 / 23174    order 28: 104086 / 39406
//	order  7: 34974 /  6720    order 15: 61484 / 24252    order 32: 118224 / 44389
//	order  8: 35155 /  7919    order 16: 63692 / 25323
//
// Orders 1-12 are the unrolled kernels (2.6-5.5x faster), orders 13-32 the generic
// loop (2.4-2.7x faster, 58-63% lower time, p=0.000 at every measured order for 1000
// and 4096 samples). The generic loop with four accumulators was slower than the
// single-accumulator one at every order and is not kept.
const maxScalarRestoreOrderNarrow = 32

// A routing ceiling above what lpcRestoreGoNarrow handles would not compile.
const _ = uint(maxLPCRestoreOrder - maxScalarRestoreOrderNarrow)
