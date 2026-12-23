package main

import (
	"bytes"
	"encoding/json"
	"maps"
	"os"
	"slices"
	"testing"

	"github.com/tphakala/go-flac/pcm"
)

// TestBaseline encodes every corpus signal at every level, checks that the result
// decodes to the input, and compares its size and hash with testdata/baseline.json.
// Any difference fails, in either direction: the encoder is deterministic and gives
// the same bytes for this corpus on every platform. QUALITY_RECORD=1 rewrites the
// baseline instead.
func TestBaseline(t *testing.T) {
	got := make(map[string]encoded, len(corpus)*(maxLevel+1)+1)
	add := func(c *codec, in *clip, level int) {
		key := caseKey(in.name, level)
		if _, ok := got[key]; ok {
			t.Errorf("%s: two signals share this name", key)
		}
		stream, _, _, err := c.measure(in, level)
		if err != nil {
			t.Error(err)
		}
		got[key] = summarize(stream)
	}
	for i := range corpus {
		in := corpus[i].clip(gateFrames)
		for level := range maxLevel + 1 {
			add(&goFLAC, in, level)
		}
	}
	// A sink that cannot seek keeps the header written before the first frame.
	noSeek := codec{name: "go-flac without seeking", decode: goFLAC.decode, encode: func(in *clip, level int) ([]byte, error) {
		var out bytes.Buffer
		err := pcm.EncodeInterleaved(&out, in.config(level), in.pcm)
		return out.Bytes(), err
	}}
	plain := signal{"noseek-16x2", 44100, 16, 2, 0, pan}
	add(&noSeek, plain.clip(gateFrames), 5)
	if t.Failed() {
		return // never record a stream that does not round trip
	}

	if os.Getenv("QUALITY_RECORD") == "1" {
		out, err := json.MarshalIndent(got, "", "  ")
		if err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile("testdata/baseline.json", append(out, '\n'), 0o644); err != nil {
			t.Fatal(err)
		}
		t.Logf("recorded %d cases", len(got))
		return
	}

	want, err := loadBaseline()
	if err != nil {
		t.Fatal(err)
	}
	for _, key := range slices.Sorted(maps.Keys(got)) {
		g := got[key]
		w, ok := want[key]
		switch {
		case !ok:
			t.Errorf("%s: not in the baseline", key)
		case g.Bytes != w.Bytes:
			t.Errorf("%s: size changed by %+d bytes (%+.3f%%), from %d to %d", key, g.Bytes-w.Bytes, change(g.Bytes, w.Bytes), w.Bytes, g.Bytes)
		case g.SHA256 != w.SHA256:
			t.Errorf("%s: bytes changed, size equal (%d bytes)", key, g.Bytes)
		}
		delete(want, key)
	}
	for _, key := range slices.Sorted(maps.Keys(want)) {
		t.Errorf("%s: in the baseline but no longer measured", key)
	}
	if t.Failed() {
		t.Log("if the change is intended, refresh the baseline with `task quality:gate:update` and explain the diff")
	}
}
