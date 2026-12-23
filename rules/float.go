//go:build ruleguard

package gorules

import "github.com/quasilyte/go-ruleguard/dsl"

// FusableProduct detects a float64 product in the LPC analysis that is added to or
// subtracted from something without a conversion around it. The compiler may fuse the
// two operations and round once instead of twice, which it does on arm64 but by default
// not on amd64, and the encoder would then write different frames on the two. See the
// package comment in internal/lpc/analyze.go.
//
// Old pattern:
//
//	sum += x * y
//
// New pattern:
//
//	sum += float64(x * y)
//
// Note: It knows the common spellings only. A product that comes from a variable or a
// function, or stands behind two signs, as in s - -(x * y), gets past it.
//
// See: https://go.dev/ref/spec#Floating_point_operators
func FusableProduct(m dsl.Matcher) {
	m.Match(
		`$s += $x * $y`, `$s += ($x * $y)`, `$s += -($x * $y)`,
		`$s -= $x * $y`, `$s -= ($x * $y)`, `$s -= -($x * $y)`,
		`$s + $x * $y`, `$s + ($x * $y)`, `$s + -($x * $y)`,
		`$s - $x * $y`, `$s - ($x * $y)`,
		`$x * $y + $s`, `($x * $y) + $s`, `-($x * $y) + $s`,
		`$x * $y - $s`, `($x * $y) - $s`, `-($x * $y) - $s`,
	).
		Where(m["x"].Type.Is("float64") &&
			m.File().PkgPath.Matches(`/internal/lpc$`) &&
			!m.File().Name.Matches(`_test\.go$`)).
		Report("write float64($x * $y), or the compiler may fuse it with the sum and round differently on arm64")
}
