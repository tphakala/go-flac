package meta

import (
	"errors"
	"fmt"
	"io"

	flac "github.com/tphakala/go-flac"
	"github.com/tphakala/go-flac/internal/bitio"
)

// Metadata block types (FLAC spec). TypePadding and TypeSeekTable are exported so the
// pcm encoder can reference them when laying out the reserved metadata region.
const (
	typeStreamInfo = 0
	// TypePadding is the PADDING metadata block type.
	TypePadding = 1
	// TypeSeekTable is the SEEKTABLE metadata block type.
	TypeSeekTable = 3
	// TypeVorbisComment (4) is parsed for its vendor string and tags; 2 APPLICATION,
	// 5 CUESHEET, 6 PICTURE are recognized and skipped by length; 127 is invalid.
	typeInvalid = 127
)

// ReadMetadata reads the stream marker (skipping a leading ID3v2 tag if present)
// and all metadata blocks, returning the STREAMINFO-derived properties. It leaves
// the reader positioned at the first audio frame.
func ReadMetadata(br *bitio.Reader) (StreamMeta, error) {
	sm, err := readMetadata(br)
	if errors.Is(err, io.EOF) {
		err = io.ErrUnexpectedEOF // metadata precedes audio; any EOF here is truncation
	}
	return sm, err
}

func readMetadata(br *bitio.Reader) (StreamMeta, error) {
	if err := skipID3v2AndMagic(br); err != nil {
		return StreamMeta{}, err
	}
	var sm StreamMeta
	haveStreamInfo := false
	first := true
	for {
		last, btype, length, err := readBlockHeader(br)
		if err != nil {
			return StreamMeta{}, err
		}
		if btype == typeInvalid {
			return StreamMeta{}, fmt.Errorf("meta: invalid block type 127: %w", flac.ErrUnsupported)
		}
		if first && btype != typeStreamInfo {
			return StreamMeta{}, flac.ErrMissingStreamInfo
		}
		switch btype {
		case typeStreamInfo:
			if !first {
				return StreamMeta{}, flac.ErrMissingStreamInfo
			}
			if length != 34 {
				return StreamMeta{}, fmt.Errorf("meta: STREAMINFO length %d != 34: %w", length, flac.ErrUnsupported)
			}
			si, mnb, mxb, mxf, err := readStreamInfo(br)
			if err != nil {
				return StreamMeta{}, err
			}
			sm.Info, sm.MinBlock, sm.MaxBlock, sm.MaxFrame = si, mnb, mxb, mxf
			haveStreamInfo = true
		case TypeSeekTable:
			body, err := readBytes(br, int(length))
			if err != nil {
				return StreamMeta{}, err
			}
			pts, err := parseSeekTable(body)
			if err != nil {
				return StreamMeta{}, err
			}
			sm.SeekPoints = pts
		case TypeVorbisComment:
			body, err := readBytes(br, int(length))
			if err != nil {
				return StreamMeta{}, err // a short read is stream truncation, not a bad tag block
			}
			vendor, comments, err := parseVorbisComment(body)
			if err != nil {
				// A VORBIS_COMMENT whose body is internally malformed (a length field
				// pointing past the block, an impossible count) is skipped, not fatal: the
				// block is optional non-audio metadata, and before it was parsed at all it
				// fell through to the default skip case, so failing the whole decode here
				// would newly reject files that used to decode. (SEEKTABLE, by contrast, has
				// always been parsed, so rejecting a malformed one is not a regression.) The
				// truncation case above still fails, since that is a corrupt stream.
				break
			}
			// The spec allows at most one VORBIS_COMMENT block; if a malformed stream
			// carries several, the last one read wins, matching the SEEKTABLE handling.
			sm.Vendor, sm.Comments = vendor, comments
		default:
			if err := skipBytes(br, int(length)); err != nil {
				return StreamMeta{}, err
			}
		}
		first = false
		if last {
			break
		}
	}
	if !haveStreamInfo {
		return StreamMeta{}, flac.ErrMissingStreamInfo
	}
	return sm, nil
}

// readBlockHeader reads the 4-byte metadata block header.
func readBlockHeader(br *bitio.Reader) (last bool, btype, length uint64, err error) {
	lb, err := br.ReadBits(1)
	if err != nil {
		return false, 0, 0, err
	}
	btype, err = br.ReadBits(7)
	if err != nil {
		return false, 0, 0, err
	}
	length, err = br.ReadBits(24)
	if err != nil {
		return false, 0, 0, err
	}
	return lb == 1, btype, length, nil
}

func skipBytes(br *bitio.Reader, n int) error {
	for range n {
		if _, err := br.ReadBits(8); err != nil {
			return err
		}
	}
	return nil
}

// skipID3v2AndMagic consumes an optional leading ID3v2 tag, then requires "fLaC".
func skipID3v2AndMagic(br *bitio.Reader) error {
	first4, err := readBytes(br, 4)
	if err != nil {
		return err
	}
	if string(first4[:3]) == "ID3" {
		// Already read 4 bytes ("ID3" + version major). Read version minor + flags +
		// 4 syncsafe size bytes, then skip the body.
		rest, err := readBytes(br, 6)
		if err != nil {
			return err
		}
		size := int(rest[2]&0x7F)<<21 | int(rest[3]&0x7F)<<14 | int(rest[4]&0x7F)<<7 | int(rest[5]&0x7F)
		// The flags byte (rest[1]) bit 4 marks a 10-byte footer not counted in size.
		if rest[1]&0x10 != 0 {
			size += 10
		}
		if err := skipBytes(br, size); err != nil {
			return err
		}
		first4, err = readBytes(br, 4)
		if err != nil {
			return err
		}
	}
	if string(first4) != "fLaC" {
		return fmt.Errorf("meta: bad stream marker %q: %w", first4, flac.ErrUnsupported)
	}
	return nil
}

// readBytes reads n bytes. n may be a length that only a block header claims, so the buffer
// starts at 64 KiB at most and doubles each time the bytes have filled it. 64 KiB holds ten
// hours of seek points at one every ten seconds. Of the seek tables and comment blocks in the
// IETF corpus only 5 are larger, all of them made to be extreme.
func readBytes(br *bitio.Reader, n int) ([]byte, error) {
	out := make([]byte, 0, min(n, 64<<10))
	for len(out) < n {
		if len(out) == cap(out) {
			out = append(make([]byte, 0, min(2*len(out), n)), out...)
		}
		b, err := br.ReadBits(8)
		if err != nil {
			if errors.Is(err, io.EOF) {
				err = io.ErrUnexpectedEOF
			}
			return nil, err
		}
		out = append(out, byte(b))
	}
	return out, nil
}
