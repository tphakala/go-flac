package main

import (
	"os"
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

// TestSpeedClipsRejectsEmptyRecording checks that a valid stream without samples, for
// which no ratio exists, is reported by name.
func TestSpeedClipsRejectsEmptyRecording(t *testing.T) {
	stream, err := goFLAC.encode(&clip{rate: 48000, bits: 16, channels: 1}, 5)
	if err != nil {
		t.Fatal(err)
	}
	path := filepath.Join(t.TempDir(), "empty.flac")
	if err := os.WriteFile(path, stream, 0o600); err != nil {
		t.Fatal(err)
	}
	if _, err := speedClips([]string{path}); err == nil || !strings.Contains(err.Error(), path) {
		t.Errorf("error %v does not name %s", err, path)
	}
}
