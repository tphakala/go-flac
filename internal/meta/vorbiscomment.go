package meta

import (
	"bytes"
	"encoding/binary"
	"strings"

	flac "github.com/tphakala/go-flac"
)

// TypeVorbisComment is the VORBIS_COMMENT metadata block type. It carries the
// stream's textual tags (a vendor string plus zero or more "NAME=value" fields).
const TypeVorbisComment = 4

// MaxMetadataBodyLen is the largest body a metadata block can carry: the block
// header's length field is 24 bits. A VORBIS_COMMENT body larger than this cannot
// be framed and must be rejected before it corrupts the header length.
const MaxMetadataBodyLen = 1<<24 - 1

// EncodeVorbisComment builds a FLAC VORBIS_COMMENT block body from a vendor string
// and a list of "NAME=value" comment strings. The layout follows the Vorbis comment
// spec as FLAC embeds it: a 32-bit little-endian vendor length, the vendor bytes, a
// 32-bit little-endian comment count, then each comment as a 32-bit little-endian
// length followed by its UTF-8 bytes. Unlike Ogg Vorbis, FLAC omits the trailing
// framing bit. These length fields are the sole little-endian quantities in FLAC's
// otherwise big-endian metadata.
func EncodeVorbisComment(vendor string, comments []string) []byte {
	size := 4 + len(vendor) + 4
	for _, c := range comments {
		size += 4 + len(c)
	}
	out := make([]byte, size)
	off := 0
	binary.LittleEndian.PutUint32(out[off:], uint32(len(vendor)))
	off += 4
	off += copy(out[off:], vendor)
	binary.LittleEndian.PutUint32(out[off:], uint32(len(comments)))
	off += 4
	for _, c := range comments {
		binary.LittleEndian.PutUint32(out[off:], uint32(len(c)))
		off += 4
		off += copy(out[off:], c)
	}
	return out
}

// Comments holds the comments of a VORBIS_COMMENT block as the stream codes them. As strings
// they could take several times the size of the block: an empty comment is 4 bytes there, and
// 16 in a []string on a 64-bit target. The zero value holds none.
type Comments struct {
	count int
	coded []byte // count fields, see cutField
}

// Tags splits every comment at its first '='. It returns nil when there are none.
func (c Comments) Tags() []flac.Tag {
	if c.count == 0 {
		return nil
	}
	tags := make([]flac.Tag, c.count)
	r := c.coded
	for i := range tags {
		var field []byte
		field, r, _ = cutField(r) // parseVorbisComment has found all of them
		tags[i].Name, tags[i].Value, _ = strings.Cut(string(field), "=")
	}
	return tags
}

// cutField cuts a field off b: a 32-bit little-endian length and that many bytes. ok is false
// when b is too short for it.
func cutField(b []byte) (field, rest []byte, ok bool) {
	if len(b) < 4 {
		return nil, nil, false
	}
	n, rest := binary.LittleEndian.Uint32(b), b[4:]
	if uint64(n) > uint64(len(rest)) {
		return nil, nil, false
	}
	return rest[:n], rest[n:], true
}

// parseVorbisComment parses a FLAC VORBIS_COMMENT block body into its vendor string
// and its "NAME=value" comments. Every length field is validated against the
// bytes remaining in the body, so a truncated or malformed block is rejected with
// flac.ErrUnsupported rather than driving an out-of-range slice. Trailing bytes after
// the last comment are ignored (some encoders pad).
func parseVorbisComment(body []byte) (vendor string, comments Comments, err error) {
	vb, r, ok := cutField(body)
	if !ok || len(r) < 4 {
		return "", Comments{}, flac.ErrUnsupported
	}
	count, coded := binary.LittleEndian.Uint32(r), r[4:]
	// The count is checked before it drives the loop. Each comment takes at least the 4 bytes
	// of its length.
	if uint64(count) > uint64(len(coded)/4) {
		return "", Comments{}, flac.ErrUnsupported
	}
	r = coded
	for range count {
		if _, r, ok = cutField(r); !ok {
			return "", Comments{}, flac.ErrUnsupported
		}
	}
	// A copy, so that the rest of the body is not kept with the comments.
	return string(vb), Comments{count: int(count), coded: bytes.Clone(coded[:len(coded)-len(r)])}, nil
}
