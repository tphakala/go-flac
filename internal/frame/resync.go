package frame

import (
	"bytes"
	"errors"
	"io"
	"math/bits"

	flac "github.com/tphakala/go-flac"
	"github.com/tphakala/go-flac/internal/bitio"
	"github.com/tphakala/go-flac/internal/crc"
)

// FindResult reports the outcome of FindNextFrame.
type FindResult int

const (
	// FrameFound: a CRC-16-valid frame, with every sample inside its bit depth,
	// begins at the returned start offset.
	FrameFound FindResult = iota
	// FrameNotFound: no valid frame begins anywhere in the buffer.
	FrameNotFound
	// FrameTruncated: the scan cannot tell. A frame start decoded cleanly until the data
	// ran out and no valid frame follows it, or the budget is used up. When budget is left
	// and the data can be continued, the caller should retry from start with more bytes.
	FrameTruncated
)

// FindNextFrame scans data byte-aligned for the first offset where the strict Decode
// succeeds, decoding that frame into dst. A FLAC frame header is byte aligned and
// begins with 0xFF followed by a byte matching b&0xFE == 0xF8 (14-bit sync + reserved
// 0 bit). Each such start whose header CRC-8 matches is fully decoded, so CRC-16 rejects
// a false sync inside residual data. A start that fails its CRCs or format checks, or
// decodes to a sample outside the frame bit depth or a Rice residual outside the signed
// 32-bit range (flac.ErrSampleOutOfRange), is skipped like a false sync. It returns the
// start offset within data, the byte length of the decoded frame, and a result code.
// When it finds no frame, start is the offset to go on from with more data: no valid
// frame begins before it.
//
// atEnd says that nothing follows data in the source. When it is false, a start that the
// data ends inside ends the scan, because more bytes may complete it. When it is true,
// such a start is skipped like a damaged one, and decides the result only if no valid
// frame follows it.
//
// budget bounds the work of a scan over bytes that look like frame starts. Every start
// that is decoded and skipped is charged to it: 1, plus 1 per 8192 samples its header
// claims and 1 per 64 KiB read for it, so that a charge follows the cost of the decode.
// Sync codes with a bad header CRC-8, valid frames, and a start that ends the scan for
// lack of data are free. Once the budget is below zero, the scan gives up at the first
// start it skips, so valid frames that directly follow each other are still found.
//
// r is scratch: it is Reset for each candidate. Callers that scan repeatedly (the
// seek probe binary search) pass one reused Reader so its owned read block is not
// reallocated per call.
func FindNextFrame(r *bitio.Reader, data []byte, atEnd bool, budget *int, si flac.StreamInfo, dst *Frame) (start, consumed int, res FindResult) {
	res = FrameNotFound
	for i := 0; ; i++ {
		next := bytes.IndexByte(data[i:], 0xFF)
		if next < 0 || i+next+1 >= len(data) {
			return max(len(data)-1, 0), 0, res // the last byte may begin a sync code
		}
		i += next
		if data[i+1]&0xFE != 0xF8 || !headerCRCOK(data[i:]) {
			continue
		}
		r.Reset(bytes.NewReader(data[i:]))
		err := Decode(r, si, dst)
		if err == nil {
			return i, int(r.BytesRead()), FrameFound
		}
		if errors.Is(err, io.ErrUnexpectedEOF) {
			if !atEnd {
				return i, 0, FrameTruncated
			}
			res = FrameTruncated // unless a valid frame follows
		}
		*budget -= 1 + int(dst.claimed>>13) + int(r.BytesRead()>>16)
		if *budget < 0 {
			return i, 0, FrameTruncated
		}
	}
}

// headerCRCOK reports whether the CRC-8 of the frame header at the start of data
// matches, or data is too short to tell. It works out only where the CRC-8 lies and
// leaves every other check to Decode, so it never turns down a header Decode accepts. It
// lets the scan pass the sync codes that occur by chance in audio data without the cost
// of a Decode call.
func headerCRCOK(data []byte) bool {
	if len(data) < 5 {
		return true
	}
	// Four fixed bytes, then the coded number, whose first byte gives its length in
	// leading ones (none for a single byte).
	n := 4 + max(1, bits.LeadingZeros8(^data[4]))
	switch data[2] >> 4 { // block size code: 8 or 16 bits at the end of the header
	case 6:
		n++
	case 7:
		n += 2
	}
	switch data[2] & 0x0F { // sample rate code: likewise
	case 12:
		n++
	case 13, 14:
		n += 2
	}
	return n >= len(data) || crc.Checksum8(data[:n]) == data[n]
}
