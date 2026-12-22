package main

import (
	"path/filepath"
	"strings"
	"testing"
)

// TestReportKeepsTablesOnError checks that a failure after the corpus table does not
// discard that table, which is what a CI run needs after a failed test.
func TestReportKeepsTablesOnError(t *testing.T) {
	var out strings.Builder
	if err := run(&out, "", []string{filepath.Join(t.TempDir(), "missing.flac")}); err == nil {
		t.Error("no error for a recording that does not exist")
	}
	if last := corpus[len(corpus)-1].name; !strings.Contains(out.String(), "| "+last+" |") {
		t.Errorf("the report has no row for %s:\n%s", last, out.String())
	}
}
