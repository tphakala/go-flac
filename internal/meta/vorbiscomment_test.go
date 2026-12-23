package meta

import (
	"encoding/binary"
	"errors"
	"runtime"
	"slices"
	"strings"
	"testing"
	"weak"

	flac "github.com/tphakala/go-flac"
)

// tagsOf returns what Tags must make of comments.
func tagsOf(comments ...string) []flac.Tag {
	if len(comments) == 0 {
		return nil
	}
	tags := make([]flac.Tag, len(comments))
	for i, c := range comments {
		tags[i].Name, tags[i].Value, _ = strings.Cut(c, "=")
	}
	return tags
}

func TestEncodeVorbisCommentLayout(t *testing.T) {
	vendor := "go-flac 1.1.0"
	comments := []string{"TITLE=Song", "ARTIST=A"}
	body := EncodeVorbisComment(vendor, comments)

	// vendor_length (LE u32) + vendor + count (LE u32) + per comment (LE u32 len + bytes).
	off := 0
	if got := binary.LittleEndian.Uint32(body[off:]); got != uint32(len(vendor)) {
		t.Fatalf("vendor_length = %d, want %d", got, len(vendor))
	}
	off += 4
	if got := string(body[off : off+len(vendor)]); got != vendor {
		t.Fatalf("vendor = %q, want %q", got, vendor)
	}
	off += len(vendor)
	if got := binary.LittleEndian.Uint32(body[off:]); got != uint32(len(comments)) {
		t.Fatalf("comment count = %d, want %d", got, len(comments))
	}
	off += 4
	for _, c := range comments {
		if got := binary.LittleEndian.Uint32(body[off:]); got != uint32(len(c)) {
			t.Fatalf("comment length = %d, want %d", got, len(c))
		}
		off += 4
		if got := string(body[off : off+len(c)]); got != c {
			t.Fatalf("comment = %q, want %q", got, c)
		}
		off += len(c)
	}
	// FLAC omits the trailing framing bit: the body ends exactly at the last comment.
	if off != len(body) {
		t.Fatalf("body has %d trailing bytes past the last comment; FLAC uses no framing bit", len(body)-off)
	}
}

func TestVorbisCommentRoundTrip(t *testing.T) {
	cases := []struct {
		name     string
		vendor   string
		comments []string
	}{
		{"empty", "", nil},
		{"vendor only", "go-flac", nil},
		{"typical", "go-flac 1.1.0", []string{"TITLE=T", "ARTIST=X"}},
		{"duplicate keys", "v", []string{"ARTIST=A", "ARTIST=B"}},
		{"utf8 value", "v", []string{"TITLE=Sång=with=equals"}},
		{"empty value", "v", []string{"COMMENT="}},
		{"empty comments", "v", []string{"", "GENRE=G", ""}},
		{"no name or no equals sign", "v", []string{"Live recording", "=nameless"}},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			body := EncodeVorbisComment(tc.vendor, tc.comments)
			gotVendor, gotComments, err := parseVorbisComment(body)
			if err != nil {
				t.Fatalf("parseVorbisComment: %v", err)
			}
			if gotVendor != tc.vendor {
				t.Errorf("vendor = %q, want %q", gotVendor, tc.vendor)
			}
			if got, want := gotComments.Tags(), tagsOf(tc.comments...); !slices.Equal(got, want) || (got == nil) != (want == nil) {
				t.Errorf("tags = %q, want %q", got, want)
			}
		})
	}
}

// TestCommentsHoldOnlyTheirBytes pins that padding after the last comment is not taken for
// one, and that neither the padding nor a long vendor string is kept with the comments.
func TestCommentsHoldOnlyTheirBytes(t *testing.T) {
	const comment = "DATE=2026"
	body := append(EncodeVorbisComment(strings.Repeat("v", 1<<16), []string{comment}), make([]byte, 1<<16)...)
	block := weak.Make(&body[0])
	_, comments, err := parseVorbisComment(body)
	if err != nil {
		t.Fatal(err)
	}
	if got, want := comments.Tags(), tagsOf(comment); !slices.Equal(got, want) {
		t.Errorf("tags = %q, want %q", got, want)
	}
	if n := cap(comments.coded); n > 64 {
		t.Errorf("a comment of %d bytes keeps %d", len(comment), n)
	}
	runtime.GC()
	if block.Value() != nil {
		t.Error("the comments point into the block and keep all of it")
	}
	runtime.KeepAlive(comments)
}

func TestParseVorbisCommentRejectsTruncation(t *testing.T) {
	full := EncodeVorbisComment("go-flac", []string{"TITLE=T", "ARTIST=X"})
	// Every strict prefix is truncated somewhere and must be rejected rather than
	// panicking on an out-of-range slice.
	for cut := range len(full) {
		if _, _, err := parseVorbisComment(full[:cut]); err == nil {
			t.Errorf("parseVorbisComment(prefix len %d) = nil error, want rejection", cut)
		} else if !errors.Is(err, flac.ErrUnsupported) {
			t.Errorf("parseVorbisComment(prefix len %d) err = %v, want ErrUnsupported", cut, err)
		}
	}
}

func TestParseVorbisCommentRejectsHugeCount(t *testing.T) {
	// A body that declares more comments than it carries must be rejected: Tags allocates
	// by the count.
	body := make([]byte, 4+0+4)
	binary.LittleEndian.PutUint32(body[0:], 0)          // vendor_length = 0
	binary.LittleEndian.PutUint32(body[4:], 0xFFFFFFFF) // count = 4 billion
	if _, _, err := parseVorbisComment(body); !errors.Is(err, flac.ErrUnsupported) {
		t.Fatalf("expected ErrUnsupported for an impossible comment count, got %v", err)
	}
}
