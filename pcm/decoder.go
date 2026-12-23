package pcm

import (
	"crypto/md5"
	"errors"
	"fmt"
	"hash"
	"io"

	flac "github.com/tphakala/go-flac"
	"github.com/tphakala/go-flac/internal/bitio"
	"github.com/tphakala/go-flac/internal/frame"
	"github.com/tphakala/go-flac/internal/meta"
	simdi32 "github.com/tphakala/simd/i32"
)

// Decoder decodes a FLAC stream into interleaved little-endian PCM, right-aligned at
// the stream's own bit depth unless WithConvertTo selects another (see OutputBitDepth).
// It implements io.Reader and io.WriterTo, and offers sample-accurate SeekToSample;
// seeking requires the underlying source to be an io.Seeker.
//
// The decoder buffers reads from its source itself, 64 KiB at a time, so an *os.File
// can be passed directly. Do not wrap a source in a bufio.Reader when seeking is
// needed: bufio.Reader does not implement io.Seeker, so SeekToSample would return
// flac.ErrSeekUnsupported.
type Decoder struct {
	br       *bitio.Reader
	rs       io.ReadSeeker // non-nil when the source is seekable
	info     flac.StreamInfo
	seekable bool

	audioStart   int64            // absolute byte offset of the first frame
	streamEnd    int64            // absolute file size
	nominalBlock int              // samples per count of a fixed-blocksize frame number, see firstSample
	learned      bool             // nominalBlock comes from the frames, see learnNumbering
	scanBudget   int              // what is left of maxScanCost in the current seek
	maxFrame     int              // STREAMINFO max frame size (0 unknown), seek-probe sizing
	seekPoints   []meta.SeekPoint // parsed SEEKTABLE points (nil when absent); narrows seeks
	vendor       string           // VORBIS_COMMENT vendor string ("" when absent)
	comments     meta.Comments    // VORBIS_COMMENT "NAME=value" fields (none when absent)

	frame      frame.Frame
	probeFrame frame.Frame  // scratch frame decoded by seek probes
	probeBuf   []byte       // bytes the last seek probe read, emptied when a seek starts; reused up to probeChunkMax
	probeOff   int64        // absolute byte offset of probeBuf[0]
	resyncR    bitio.Reader // reusable scratch reader for the resync scan (avoids per-probe alloc)
	buf        []byte       // packed PCM backing buffer, reused across frames
	pending    []byte       // unread window into buf
	bytesPS    int          // bytes per sample = ceil(bps/8)
	md5        hash.Hash
	decoded    uint64 // inter-channel samples decoded so far
	seeked     bool   // a seek happened; disables the end-of-stream MD5 and sample-count checks
	skipMD5    bool   // caller opted out of MD5 hashing + verification (SkipMD5Verification)
	convertTo  int    // WithConvertTo target bit depth, valid only when convertSet
	convertSet bool   // WithConvertTo was given for this NewDecoder or Reset call
	outBits    int    // bit depth of the samples Read yields (native when no conversion)
	done       bool
	err        error
}

var (
	_ io.Reader   = (*Decoder)(nil)
	_ io.WriterTo = (*Decoder)(nil)
)

// DecoderOption configures a Decoder at construction (NewDecoder) or when it is
// rebound to a new stream (Reset). Options are applied after the stream header is
// parsed and before any audio is decoded. See SkipMD5Verification and WithConvertTo.
type DecoderOption func(*Decoder)

// SkipMD5Verification disables the decoder's MD5 integrity check: the decoder does not
// hash decoded PCM and does not compare it against the stream's STREAMINFO MD5 at end
// of stream, removing the MD5 pass from the decode hot path for callers that trust the
// source or verify it elsewhere. The decoded samples are identical; only
// flac.ErrMD5Mismatch can no longer be returned. The cheaper sample-count truncation
// check (flac.ErrTruncatedStream) still runs. The policy applies to the NewDecoder or
// Reset call it is passed to and is not remembered across a later Reset.
func SkipMD5Verification() DecoderOption {
	return func(d *Decoder) { d.skipMD5 = true }
}

// WithConvertTo makes the decoder emit signed little-endian integer PCM at bitDepth
// bits per sample, which must be 8, 16, 24 or 32; any other value (including 0) makes
// NewDecoder or Reset fail with an error wrapping flac.ErrUnsupported.
//
// Conversion shifts each sample by bitDepth minus the stream's STREAMINFO bit depth
// (not its container width), so a 12-bit stream converted to 16 is scaled up by 4 bits.
// Widening is exact; narrowing truncates with an arithmetic shift (no rounding, no
// dither). 8-bit output is signed, like FLAC's native 8-bit and go-wav's WithConvertTo.
// A frame whose header declares a depth other than the STREAMINFO depth is rejected with
// flac.ErrStreamInfoMismatch before any conversion.
//
// Info() is unaffected and keeps describing the stream, including its native BitDepth;
// OutputBitDepth reports the converted width. MD5 verification runs on the native
// samples and works unchanged, and seeking still positions in samples. The option
// applies to the NewDecoder or Reset call it is passed to and is not remembered across
// a later Reset, like SkipMD5Verification. If given more than once, the last value wins.
func WithConvertTo(bitDepth int) DecoderOption {
	return func(d *Decoder) { d.convertTo, d.convertSet = bitDepth, true }
}

// NewDecoder reads the stream marker and metadata from r, returning a Decoder with Info
// populated. Options (for example SkipMD5Verification or WithConvertTo) configure the
// decoder before any audio is decoded; an invalid option value, such as a WithConvertTo
// depth other than 8, 16, 24 or 32, returns an error wrapping flac.ErrUnsupported.
func NewDecoder(r io.Reader, opts ...DecoderOption) (*Decoder, error) {
	d := &Decoder{}
	if err := d.init("NewDecoder", r); err != nil {
		return nil, err
	}
	if err := d.applyOptions("NewDecoder", opts); err != nil {
		return nil, err
	}
	return d, nil
}

// Reset rebinds the decoder to a new source r and parses its stream header,
// reusing the decoder's owned buffers (the read buffer, the frame and packed-PCM
// scratch, and the MD5 hash) instead of allocating them again. It lets a caller
// that decodes many streams, or pools decoders through a sync.Pool, pay the
// per-decoder setup cost once rather than per stream; per-frame decoding is
// already allocation-free. A zero-value Decoder (new(Decoder)) is a valid Reset
// target, which is the sync.Pool pattern.
//
// Reset reads from r's current position and does not reposition it; any read-ahead
// buffered from a previous source is discarded. Retained buffers keep their
// high-water size, so a decoder reused across streams of differing shapes holds
// the largest buffer it has needed. The exception is the window that a seek reads
// its source into, which is given up after the seek when it has grown past 1 MiB.
// As with NewDecoder, seeking requires r to be an io.Seeker.
//
// On success the decoder behaves exactly as a fresh NewDecoder(r, opts...) would. If
// Reset returns an error the decoder must not be used except through another Reset,
// which fully recovers it; a nil r is rejected before any state changes, so the
// previous stream stays intact.
//
// Options apply to this call only: a decoder built with SkipMD5Verification and later
// Reset without it verifies again, so pass the option on every Reset that should keep
// skipping (matching how Encoder.Reset re-derives its behavior from cfg each call). The
// same holds for WithConvertTo. An invalid option value (a WithConvertTo depth other
// than 8, 16, 24 or 32) makes Reset return an error wrapping flac.ErrUnsupported and
// leaves the decoder in the same recoverable failed state as a bad header.
func (d *Decoder) Reset(r io.Reader, opts ...DecoderOption) error {
	if err := d.init("Reset", r); err != nil {
		return err
	}
	return d.applyOptions("Reset", opts)
}

// applyOptions runs opts after a successful init, then derives the output format and
// validates the WithConvertTo target. On an invalid target it clears the stream state
// the same way a failed header parse does (including seekable, so SeekToSample cannot
// revive the decoder) and poisons the decoder until the next Reset.
func (d *Decoder) applyOptions(op string, opts []DecoderOption) error {
	for _, opt := range opts {
		opt(d)
	}
	d.outBits = d.info.BitDepth
	if d.convertSet {
		switch d.convertTo {
		case 8, 16, 24, 32:
		default:
			err := fmt.Errorf("go-flac/pcm: %s: WithConvertTo: output bit depth %d (want 8, 16, 24 or 32): %w", op, d.convertTo, flac.ErrUnsupported)
			d.clearStream()
			d.err = err
			return err
		}
		d.outBits = d.convertTo
	}
	return nil
}

// init rebinds the decoder to r and parses the stream header. It backs both
// NewDecoder and Reset; op names the caller in error messages. Every per-stream
// field is cleared before the header is parsed, so a failed parse leaves no stale
// stream visible and the decoder stays recoverable by a later init.
func (d *Decoder) init(op string, r io.Reader) error {
	if r == nil {
		return fmt.Errorf("go-flac/pcm: %s: nil reader", op)
	}
	rs, seekable := r.(io.ReadSeeker)
	var base int64
	if seekable {
		// Capture the absolute position where the FLAC stream begins, before any byte
		// is consumed, so audioStart is absolute even if r was advanced past a header.
		b, err := rs.Seek(0, io.SeekCurrent)
		if err != nil {
			seekable = false // advertises io.Seeker but cannot seek; decode forward-only
		} else {
			base = b
		}
	}

	// Reuse the owned read buffer (streamReadBlock) and the MD5 hash across streams. Both are
	// nil on a zero-value (pooled) decoder, and br is nil after a failed seek
	// (seekFailed), so fall back to construction in those cases.
	if d.br == nil {
		d.br = bitio.NewReaderSize(r, streamReadBlock)
	} else {
		d.br.Reset(r)
	}
	if d.md5 == nil {
		d.md5 = md5.New()
	} else {
		d.md5.Reset()
	}

	d.clearStream()

	sm, err := meta.ReadMetadata(d.br)
	if err != nil {
		d.err = err // poisoned, but a later Reset clears this and recovers the decoder
		return err
	}

	if seekable {
		audioStart := base + d.br.BytesRead()
		resume, serr := rs.Seek(0, io.SeekCurrent) // read-ahead-advanced absolute file pos
		var streamEnd int64
		if serr == nil {
			streamEnd, serr = rs.Seek(0, io.SeekEnd)
		}
		if serr == nil {
			if _, rerr := rs.Seek(resume, io.SeekStart); rerr != nil { // restore; owned read-ahead buffer stays valid
				// The cursor was advanced to EOF to measure length but cannot be restored,
				// so the reader can no longer forward-decode: surface this as a hard error.
				d.err = rerr
				return rerr
			}
			d.rs = rs
			d.seekable = true
			d.audioStart = audioStart
			d.streamEnd = streamEnd
			if sm.MinBlock == sm.MaxBlock {
				d.nominalBlock = sm.MaxBlock
			}
			d.maxFrame = sm.MaxFrame
			d.seekPoints = sm.SeekPoints
		}
		// If serr != nil the source advertises io.Seeker but cannot be measured (no
		// SeekEnd support, etc.). The failed SeekCurrent/SeekEnd leaves the read cursor
		// in place, so the decoder degrades to forward-only (seekable stays false)
		// rather than failing construction.
	}
	// Commit the stream's identity only once init has fully succeeded, so any failed
	// init (a bad header, or the seek-restore failure above) leaves Info() zero,
	// matching the poisoned-decoder contract uniformly across every failure path.
	d.info = sm.Info
	d.bytesPS = (sm.Info.BitDepth + 7) / 8
	// Tags are recovered regardless of seekability; they are absent (empty) unless the
	// stream carried a VORBIS_COMMENT block.
	d.vendor = sm.Vendor
	d.comments = sm.Comments
	return nil
}

// clearStream clears every per-stream field so nothing from a previous stream (or a
// partially parsed failed one) can leak into this decode. It leaves br and md5 alone.
// The reused buffers (frame, probeFrame, probeBuf, resyncR, buf) carry no cross-stream
// meaning: each is emptied or fully rewritten before it is read.
func (d *Decoder) clearStream() {
	d.info = flac.StreamInfo{}
	d.bytesPS = 0
	d.pending = nil
	d.decoded = 0
	d.seeked = false
	// Re-derive the MD5 and conversion policy each init: NewDecoder and Reset apply their
	// options after init, so a reused decoder honors the current call's options, not a
	// prior call's.
	d.skipMD5 = false
	d.convertTo, d.convertSet = 0, false
	d.outBits = 0
	d.done = false
	d.err = nil
	d.rs = nil
	d.seekable = false
	d.audioStart = 0
	d.streamEnd = 0
	d.nominalBlock = 0
	d.learned = false
	d.maxFrame = 0
	d.seekPoints = nil
	d.vendor = ""
	d.comments = meta.Comments{}
}

// Info returns the stream's STREAMINFO-derived properties. It always describes the
// stream itself, so Info().BitDepth is the native depth even under WithConvertTo; see
// OutputBitDepth for the depth of the samples Read yields.
func (d *Decoder) Info() flac.StreamInfo { return d.info }

// OutputBitDepth returns the bit depth of the samples Read and WriteTo yield: the
// WithConvertTo target when that option was given, otherwise the stream's own
// Info().BitDepth. Each sample occupies (OutputBitDepth()+7)/8 little-endian bytes.
// It is 0 on a decoder whose NewDecoder or Reset failed.
func (d *Decoder) OutputBitDepth() int { return d.outBits }

// Vendor returns the VORBIS_COMMENT vendor string. It is "" both when the stream
// carried no VORBIS_COMMENT block and when the block declared an empty vendor string,
// so "" alone does not distinguish the two. The string is returned verbatim and is
// not validated as UTF-8, so a stream written by another tool may yield a value that
// is not valid UTF-8; the go-flac encoder rejects non-UTF-8 vendor strings, so a
// vendor string written by this package always round-trips as valid UTF-8.
func (d *Decoder) Vendor() string { return d.vendor }

// Tags returns the stream's VORBIS_COMMENT fields as ordered flac.Tag values, each
// split at the first '=' of its "NAME=value" comment. It returns nil both when the
// stream carried no VORBIS_COMMENT block and when the block carried no comment fields
// (a vendor-only block), so nil alone does not distinguish the two. A comment with no
// '=' yields a Tag whose Name is the whole string and whose Value is empty. Order and
// duplicate names are preserved. Values are returned verbatim and are not validated as
// UTF-8: a value stored by another tool as non-UTF-8 bytes is returned unchanged. The
// go-flac encoder rejects non-UTF-8 values, so tags written by this package always
// round-trip as valid UTF-8. Each call returns a fresh copy.
func (d *Decoder) Tags() []flac.Tag {
	return d.comments.Tags()
}

// streamReadBlock is the size of the decoder's read buffer; each refill asks the
// caller's source for up to that many bytes. The source is read directly with no
// bufio in between, so on an *os.File each refill is one read call; 64 KiB cuts a
// 1.2 MB file from about 150 calls to about 20. Decode throughput measured the same
// as with the 8 KiB bitio default (BenchmarkDecodeReuse). Only this reader uses it:
// the per-frame and resync readers keep the bitio default.
const streamReadBlock = 64 << 10 // 64 KiB

// The first read of a seek probe asks for two frames of the STREAMINFO max frame size,
// which hold a whole frame wherever the probe starts, or for probeChunkDefault bytes when
// that size is unknown. The size is an unchecked claim of the stream, so it is only a
// hint, kept between probeChunkMin and probeChunkMax: one that is too large costs at most
// 1 MiB per read, and one that is too small costs further reads, because the window
// doubles while a frame does not fit. probeChunkMin is also the byte range searchFrame
// scans forward, so one or two reads normally serve that scan.
const (
	probeChunkMin     = 1 << 16 // 64 KiB
	probeChunkDefault = 1 << 18 // 256 KiB
	probeChunkMax     = 1 << 20 // 1 MiB
)

// maxProbeWindow caps the doubling of a seek-probe read. A real FLAC frame is far smaller,
// so this bounds what a probe buffers if a frame that seems to run on would otherwise
// drive the probe window to the whole stream. A frame that does not fit is left to
// decodeAt, which like Read buffers all of it.
const maxProbeWindow = 1 << 24 // 16 MiB

// maxScanCost is the budget of one seek for frame starts that turn out not to be good
// frames, in the units of frame.FindNextFrame. An intact file spends next to nothing,
// because a false start with a valid header CRC-8 is rare; a damaged stereo frame of 4096
// samples costs 2 and the largest frame 65 or more. The probes of one seek overlap, so
// what a run of damaged frames costs depends on where it lies. In streams of noise the
// shortest runs found to fail a seek were just under 80 stereo frames of 4096 samples, 29
// of 16384, and 2 frames of the largest kind, 8 channels of 65535 samples.
const maxScanCost = 1024

// SeekToSample positions the decoder so the next Read/WriteTo yields audio starting at
// sampleIndex. It requires the source to be an io.Seeker. It returns the sample index
// positioned at, which is sampleIndex unless one of the cases below applies. Seeking to
// or past a known TotalSamples, or past the last frame of an unknown-length stream,
// positions at end-of-stream and returns the stream's total sample count (the next read
// is io.EOF). A negative index returns ErrInvalidSeek; a non-seekable source returns
// ErrSeekUnsupported.
//
// When the frame that holds sampleIndex is damaged or missing, the seek lands on the
// next good frame it finds and returns that frame's first sample, which is past
// sampleIndex. When it finds none, it fails with an error for what comes after the last
// good frame it passed: flac.ErrTruncatedStream when the source ends there and
// TotalSamples is known, that and io.ErrUnexpectedEOF when it ends inside the frame
// there, and flac.ErrCRCMismatch, flac.ErrUnsupported or flac.ErrSampleOutOfRange when
// that frame is damaged. With TotalSamples known, bytes there that are no frame, such as
// a tag, also give flac.ErrUnsupported. The work a seek spends on damaged frames is
// limited. One that meets too many of them gives up with the error for what follows the
// last good frame it passed, even when a good frame comes later. How many depends on where
// they lie and on their size: of the order of a hundred in a row for frames of 4096 stereo
// samples, but only a couple for 65535 samples in 8 channels. A seek also fails when
// STREAMINFO does not say how the frames are numbered and too few good ones are left to
// tell.
//
// An unknown-length stream cannot show that frames are missing, so a target past its
// last good frame normally positions at the end of that frame. The seek fails instead
// when the source ends inside a later frame, after its first two bytes, or when a
// damaged frame whose sync code is intact directly follows the last good one. Other
// trailing bytes, such as a tag, are ignored unless they look like a cut frame or like too
// many damaged ones.
//
// A target in an earlier, good frame still lands, unless the numbering cannot be told or
// the limit above is reached first. Reading on from there reports a cut or damaged frame
// when it gets to it, but missing frames read as a plain io.EOF, because a seek turns the
// end-of-stream checks off.
//
// A seek whose target lies in a frame that declares a sample rate, channel count or bit
// depth other than STREAMINFO fails with an error wrapping flac.ErrStreamInfoMismatch,
// in the hard-failed state described below; the search does not skip such a frame the
// way it skips one with a bad CRC. A disagreeing frame the search passes on the way does
// not stop it, so a target in an earlier or later frame that agrees with STREAMINFO
// still lands, and reading on from there fails at the next frame that disagrees.
//
// A seek that fails after those two argument checks leaves the decoder in a hard-failed
// state, whether the failure came from the source (an I/O error while probing) or from
// the stream itself (a missing, cut or damaged frame, or one that disagrees with
// STREAMINFO). The error is sticky, so a subsequent Read or WriteTo returns it
// rather than resuming from an indeterminate position. Retrying the seek, once the
// condition that caused it is gone, clears the state. ErrInvalidSeek and
// ErrSeekUnsupported are argument and capability errors that touch no state, so they
// leave the decoder readable.
func (d *Decoder) SeekToSample(sampleIndex int64) (int64, error) {
	if !d.seekable {
		return 0, flac.ErrSeekUnsupported
	}
	if sampleIndex < 0 {
		return 0, flac.ErrInvalidSeek
	}
	if total := int64(d.info.TotalSamples); total > 0 && sampleIndex >= total {
		return d.seekToEnd(total)
	}
	d.probeBuf = d.probeBuf[:0] // the source may have changed since the last seek read it
	d.scanBudget = maxScanCost
	fr, ok, err := d.searchFrame(sampleIndex)
	if cap(d.probeBuf) > probeChunkMax {
		// Long or damaged frames made it grow, and only the search needed it.
		d.probeBuf = nil
		d.resyncR.Reset(nil) // it reads from probeBuf
	}
	if err != nil {
		return d.seekFailed(err)
	}
	if !ok { // past the last frame of an unknown-length stream
		return d.seekToEnd(fr.next)
	}
	landed, err := d.land(fr, sampleIndex)
	if err != nil {
		return d.seekFailed(err)
	}
	if total := int64(d.info.TotalSamples); total > 0 && landed > total {
		// A corrupt stream whose frame numbers disagree with the declared STREAMINFO total
		// can overshoot past it; never report a position beyond the stream's bounds.
		landed = total
	}
	return landed, nil
}

// seekFailed marks the decoder unusable after a seek failed part-way, and returns the
// error for SeekToSample to propagate. Every stage past the argument checks (the search
// and the landing) repositions the shared d.rs cursor, so on failure d.br's
// buffered bytes and logical position no longer correspond to the source, and d.pending
// may hold samples from the abandoned position. A caller that treats the seek error as
// non-fatal and reads on would otherwise resume from the wrong offset and get silently
// corrupted audio, so the error is made sticky instead: Read and WriteTo both surface
// d.err before touching the reader. Dropping d.br keeps a stale reader from being used
// even if some future path skips that gate. The state is recoverable, not terminal: a
// later successful seek rebuilds d.br and clears d.err in land.
func (d *Decoder) seekFailed(err error) (int64, error) {
	d.err = err
	d.pending = nil
	d.br = nil
	return 0, err
}

// foundFrame locates the frame a seek last decoded into d.probeFrame.
type foundFrame struct {
	end         int64 // absolute byte offset just past the frame
	first, next int64 // the frame holds samples first to next-1
}

// searchFrame finds the frame that contains target, or the next good frame it can find
// when that one is damaged or missing, and leaves it decoded in d.probeFrame. ok is false
// when target lies past the end of an unknown-length stream; found.next is then the end
// sample of the last good frame (0 when there is none). When neither the probes nor
// decodeAt find a good frame, it returns the error of decodeAt.
//
// The search halves the byte range by probing its midpoint and, once the range is small,
// scans forward from lo. lo only ever moves past good frames that end at or before
// target, and only a probe at lo gives a verdict, so a wrong hi costs time, not
// correctness. When lo reaches a hi that came from a SEEKTABLE point, the point was wrong
// and hi goes back to the end of the source. That changes no result, only how many frames
// the search steps through: it would otherwise go on from lo frame by frame.
//
// A frame whose number STREAMINFO does not explain makes the search learn the numbering
// from the first frames, once per stream, before it uses the frame's position.
func (d *Decoder) searchFrame(target int64) (found foundFrame, ok bool, err error) {
	const linearWindow = probeChunkMin // bytes; below this, scan forward frame by frame
	lo, hi := d.narrowBySeekTable(target, d.audioStart, d.streamEnd)
	narrowed := lo > d.audioStart // by a point not yet shown to lie before target
	capped := hi < d.streamEnd    // by a point not yet shown to lie past target
	var end int64                 // end sample of the last good frame passed
	for {
		b := lo
		if hi-lo > linearWindow {
			b += (hi - lo) / 2
		}
		fr, res, err := d.probe(b)
		if err != nil {
			return foundFrame{}, false, err
		}
		if res == frame.FrameFound && d.unexplained() {
			if err := d.learnNumbering(); err != nil {
				return foundFrame{}, false, err
			}
			continue // learning decoded other frames into d.probeFrame
		}
		if res != frame.FrameFound || fr.first > target {
			if b > lo {
				hi, capped = b, false // the frame holding target, if there is one, starts below b
				continue
			}
			if narrowed {
				// A SEEKTABLE is untrusted: its point may lie past the target frame, so
				// search the whole audio range before giving a verdict.
				lo, hi, narrowed, capped = d.audioStart, d.streamEnd, false, false
				continue
			}
		}
		if res != frame.FrameFound {
			fr, err = d.decodeAt(lo)
			if res == frame.FrameNotFound && d.info.TotalSamples == 0 &&
				(errors.Is(err, flac.ErrTruncatedStream) || errors.Is(err, frame.ErrNoSync)) {
				// Nothing is left at lo, or bytes that are no frame, such as a tag.
				return foundFrame{next: end}, false, nil
			}
			if err != nil {
				return foundFrame{}, false, err
			}
			if d.unexplained() { // as above
				if err := d.learnNumbering(); err != nil {
					return foundFrame{}, false, err
				}
				continue
			}
		}
		if target < fr.next {
			return fr, true, nil
		}
		lo, end, narrowed = fr.end, fr.next, false
		if capped && lo >= hi {
			hi, capped = d.streamEnd, false
		}
	}
}

// decodeAt strictly decodes the frame at absolute offset b into d.probeFrame. Its error
// is flac.ErrTruncatedStream when the source holds nothing at b, and otherwise the one
// Read reports for the bytes there. It decodes through d.br, so unlike probe it has no
// limit on the frame size; what it buffers is bounded by the bytes the source holds.
func (d *Decoder) decodeAt(b int64) (foundFrame, error) {
	if b >= d.streamEnd { // do not chase a source that grew since it was measured
		return foundFrame{}, flac.ErrTruncatedStream
	}
	if err := d.moveReader(b); err != nil {
		return foundFrame{}, err
	}
	if err := frame.Decode(d.br, d.info, &d.probeFrame); err != nil {
		if errors.Is(err, io.EOF) { // the source shrank since it was measured
			return foundFrame{}, flac.ErrTruncatedStream
		}
		return foundFrame{}, cutFrameError(err)
	}
	return d.probed(d.br.BytesRead()), nil
}

// moveReader repositions the source and d.br at absolute offset pos.
func (d *Decoder) moveReader(pos int64) error {
	if _, err := d.rs.Seek(pos, io.SeekStart); err != nil {
		return err
	}
	if d.br == nil { // dropped by seekFailed
		d.br = bitio.NewReaderSize(d.rs, streamReadBlock)
	}
	d.br.ResetAt(d.rs, pos)
	return nil
}

// probed describes the frame just decoded into d.probeFrame, which ends at offset end.
func (d *Decoder) probed(end int64) foundFrame {
	first := d.firstSample(&d.probeFrame)
	return foundFrame{end: end, first: first, next: first + int64(d.probeFrame.BlockSize)}
}

// firstSample returns the first inter-channel sample index of a decoded frame. For the
// number of a fixed-blocksize frame it goes by d.nominalBlock: the block size when the
// numbers count frames, 1 when they count samples, and 0 while neither is known.
func (d *Decoder) firstSample(fr *frame.Frame) int64 {
	if fr.VariableBlockSize {
		return int64(fr.Number) // coded sample number
	}
	return int64(fr.Number) * int64(d.nominalBlock)
}

// probe finds the first CRC-16-valid frame, with all samples inside its bit depth,
// at or after absolute offset b, decoding it into d.probeFrame. res is FrameFound with
// the frame's position; FrameNotFound when no frame starts between b and the end of the
// source; or FrameTruncated when the scan cannot tell: one may start there but is
// incomplete, because the source ends inside it with no good frame after it, or a window
// of maxProbeWindow bytes does, or d.scanBudget is used up. It does not disturb d.br.
//
// It looks first in the bytes the previous probe of this seek read, so a forward scan
// does not read them again for every frame. Only a whole frame found there counts: what
// is missing or cut there may go on in the source, so the scan then goes on with a read.
//
// Within one probe b only moves forward, over bytes in which no good frame starts, so
// until the budget is used up a rejected frame start is charged once per probe.
func (d *Decoder) probe(b int64) (fr foundFrame, res frame.FindResult, err error) {
	if off := b - d.probeOff; off >= 0 && off < int64(len(d.probeBuf)) {
		s, consumed, found := frame.FindNextFrame(&d.resyncR, d.probeBuf[off:], false, &d.scanBudget, d.info, &d.probeFrame)
		if found == frame.FrameFound {
			return d.probed(b + int64(s+consumed)), frame.FrameFound, nil
		}
		b += int64(s)
	}
	window := int64(probeChunkDefault)
	if d.maxFrame > 0 {
		window = min(max(2*int64(d.maxFrame), probeChunkMin), probeChunkMax)
	}
	for b < d.streamEnd {
		n := min(d.streamEnd-b, window)
		if _, err = d.rs.Seek(b, io.SeekStart); err != nil {
			return foundFrame{}, frame.FrameNotFound, err
		}
		if int64(cap(d.probeBuf)) < n {
			d.probeBuf = make([]byte, n)
		}
		buf := d.probeBuf[:n]
		rn, rerr := io.ReadFull(d.rs, buf)
		if rerr != nil && !errors.Is(rerr, io.ErrUnexpectedEOF) && !errors.Is(rerr, io.EOF) {
			return foundFrame{}, frame.FrameNotFound, rerr
		}
		buf = buf[:rn] // only the bytes actually read; the reused buffer tail is stale
		d.probeBuf, d.probeOff = buf, b
		// A short read means the source ended before the measured streamEnd (truncated
		// since NewDecoder measured it), so this is the physical end of the stream.
		atEnd := b+int64(rn) >= d.streamEnd || int64(rn) < n
		s, consumed, found := frame.FindNextFrame(&d.resyncR, buf, atEnd, &d.scanBudget, d.info, &d.probeFrame)
		switch found {
		case frame.FrameFound:
			return d.probed(b + int64(s+consumed)), frame.FrameFound, nil
		case frame.FrameTruncated:
			if atEnd || window >= maxProbeWindow || d.scanBudget < 0 {
				return foundFrame{}, frame.FrameTruncated, nil
			}
			window = min(2*window, maxProbeWindow) // so that it may hold the cut frame
		default: // FrameNotFound
			if atEnd {
				return foundFrame{}, frame.FrameNotFound, nil
			}
		}
		b += int64(s)
	}
	return foundFrame{}, frame.FrameNotFound, nil
}

// unexplained reports whether d.probeFrame has a number that STREAMINFO does not explain
// and learnNumbering has not looked into yet, so that its position is not known: STREAMINFO
// gives no single block size, or one that the frame exceeds.
func (d *Decoder) unexplained() bool {
	return !d.learned && !d.probeFrame.VariableBlockSize && d.probeFrame.BlockSize > d.nominalBlock
}

// learnNumbering finds out from the first two good frames what the numbers of
// fixed-blocksize frames count, for a stream whose STREAMINFO does not say: it gives
// different minimum and maximum block sizes, or none, or a maximum the frames exceed.
// Numbers that count frames grow by one per frame, plus one for each frame missing in
// between. Numbers that count samples, as some encoders wrote them before the format had
// a bit to say so, grow by at least the block size. STREAMINFO cannot tell the two apart,
// because some encoders also count a short last block as the minimum.
//
// It always starts at the first frame, so the outcome does not depend on the frame that
// made it necessary. When there are not enough good frames to tell it returns the error
// for what follows the first one and stores nothing. It leaves some other frame in
// d.probeFrame.
func (d *Decoder) learnNumbering() error {
	first, res, err := d.probe(d.audioStart)
	if err == nil && res != frame.FrameFound {
		first, err = d.decodeAt(d.audioStart) // larger than the probe window, or an error
	}
	if err != nil {
		return err
	}
	num, step := d.probeFrame.Number, d.probeFrame.BlockSize
	_, res, err = d.probe(first.end)
	if err != nil {
		return err
	}
	if res != frame.FrameFound {
		_, err = d.decodeAt(first.end) // as above
	}
	// A probe that gave up on the budget does not show that no other good frame is left. Nor
	// does one whose last read stopped before the end of the source, at the largest window
	// or because the source has shrunk.
	gaveUp := res == frame.FrameTruncated && d.scanBudget < 0 ||
		max(first.end, d.probeOff+int64(len(d.probeBuf))) < d.streamEnd
	switch {
	case err == nil && d.probeFrame.Number >= num+uint64(step):
		step = 1
	case err != nil && (num > 0 || gaveUp): // the only good frame: number 0 is sample 0 either way
		return fmt.Errorf("go-flac/pcm: SeekToSample: too few good frames to tell how they are numbered: %w", err)
	}
	d.nominalBlock, d.learned = step, true
	return nil
}

// land delivers the frame the search left in d.probeFrame, from sample target on (or
// from its first sample when the search overshot target), and positions the reader at
// the frame that follows. It returns the sample index actually positioned at.
//
// The frame is swapped into d.frame rather than decoded again, so what the search
// accepted is exactly what is delivered even if the source changes in between.
func (d *Decoder) land(fr foundFrame, target int64) (int64, error) {
	if err := checkFrameStreamInfo("Decoder.SeekToSample", &d.probeFrame, d.info); err != nil {
		return 0, err
	}
	if err := d.moveReader(fr.end); err != nil {
		return 0, err
	}
	d.frame, d.probeFrame = d.probeFrame, d.frame
	d.seeked = true
	d.done = false
	d.err = nil
	d.packFrame(false) // seeked is set above, so no hashing
	target = max(target, fr.first)
	drop := (target - fr.first) * int64(len(d.frame.Channels)) * int64((d.outBits+7)/8)
	d.pending = d.buf[drop:]
	return target, nil
}

// seekToEnd positions the decoder at end-of-stream so the next read is io.EOF, and
// returns total (the stream's sample count).
func (d *Decoder) seekToEnd(total int64) (int64, error) {
	d.seeked = true
	d.done = true
	d.pending = nil
	d.err = nil
	return total, nil
}

// narrowBySeekTable tightens [lo, hi] using the bracketing SEEKTABLE points, and returns
// it unchanged when there are none. The points are untrusted: see searchFrame.
func (d *Decoder) narrowBySeekTable(target, lo, hi int64) (newLo, newHi int64) {
	newLo, newHi = lo, hi
	for _, p := range d.seekPoints {
		// Ignore a corrupt seek point whose byte offset is negative (overflow on the
		// uint64 -> int64 conversion) or points outside the audio region, so it cannot
		// push the search bounds out of [audioStart, streamEnd].
		if int64(p.ByteOffset) < 0 || int64(p.ByteOffset) > d.streamEnd-d.audioStart {
			continue
		}
		off := d.audioStart + int64(p.ByteOffset)
		if int64(p.SampleNumber) <= target && off > newLo {
			newLo = off
		}
		if int64(p.SampleNumber) > target && off < newHi {
			newHi = off
		}
	}
	return newLo, newHi
}

// decodeNextFrame decodes one frame, packs its PCM into d.buf, and feeds MD5.
// d.pending is a window into d.buf that Read/WriteTo drain. Packing into d.buf
// (reset to d.buf[:0]) keeps the backing array stable across frames, so append
// reuses capacity instead of reallocating once it is warmed up. It returns io.EOF
// when the stream ends cleanly.
func (d *Decoder) decodeNextFrame() error {
	if d.done {
		return io.EOF
	}
	err := frame.Decode(d.br, d.info, &d.frame)
	if err != nil {
		if errors.Is(err, io.EOF) {
			return d.finish() // clean end at a frame boundary
		}
		d.err = cutFrameError(err)
		return d.err
	}
	if err := checkFrameStreamInfo("Decoder", &d.frame, d.info); err != nil {
		d.err = err
		return err
	}
	d.decoded += uint64(d.frame.BlockSize)
	// MD5 is meaningless once frames have been skipped, or when opted out.
	d.packFrame(!d.seeked && !d.skipMD5)
	d.pending = d.buf
	return nil
}

// cutFrameError adds flac.ErrTruncatedStream to the io.ErrUnexpectedEOF frame.Decode
// returns for a frame the source ends inside, and returns any other error unchanged.
func cutFrameError(err error) error {
	if errors.Is(err, io.ErrUnexpectedEOF) {
		return fmt.Errorf("%w: %w", flac.ErrTruncatedStream, err)
	}
	return err
}

// checkFrameStreamInfo returns an error wrapping flac.ErrStreamInfoMismatch when
// the decoded frame fr declares a sample rate, channel count or bit depth other
// than si, and nil otherwise. frame.Decode resolves a header's "from STREAMINFO"
// (code 0) rate and depth to the STREAMINFO values, so a conforming frame always
// matches; a frame that explicitly declares other values cannot be delivered as
// STREAMINFO-layout PCM: appendPacked packs the frame's own channels at the
// STREAMINFO byte width, while callers interleave by Info().Channels. Callers
// run it only on a frame frame.Decode accepted, so CRC and sample-range verdicts
// keep precedence. The seek probe (frame.FindNextFrame) deliberately does not
// call it, so frame positions stay findable in a stream that changes format.
// op names the caller in the error text.
func checkFrameStreamInfo(op string, fr *frame.Frame, si flac.StreamInfo) error {
	if len(fr.Channels) == si.Channels && fr.SampleRate == si.SampleRate && fr.BitsPerSample == si.BitDepth {
		return nil
	}
	return fmt.Errorf("go-flac/pcm: %s: frame (%d Hz, %d ch, %d bps) disagrees with STREAMINFO (%d Hz, %d ch, %d bps): %w",
		op, fr.SampleRate, len(fr.Channels), fr.BitsPerSample, si.SampleRate, si.Channels, si.BitDepth, flac.ErrStreamInfoMismatch)
}

// packFrame packs d.frame into d.buf at the output width. When hashNative is set it first
// feeds the native packed bytes to MD5, which STREAMINFO's signature is defined over.
func (d *Decoder) packFrame(hashNative bool) {
	shift := d.outBits - d.info.BitDepth // 0 with no conversion or target == native depth
	if shift == 0 || hashNative {
		d.buf = appendPacked(d.buf[:0], &d.frame, d.bytesPS)
		if hashNative {
			d.md5.Write(d.buf)
		}
	}
	if shift != 0 { // rescale after hashing, then repack at the output width
		shiftSamples(&d.frame, shift)
		d.buf = appendPacked(d.buf[:0], &d.frame, (d.outBits+7)/8)
	}
}

// finish verifies the stream MD5 (unless the caller passed SkipMD5Verification) and
// the sample count, when not seeked, and marks the decoder done.
func (d *Decoder) finish() error {
	d.done = true
	if !d.seeked {
		var zero [16]byte
		if !d.skipMD5 && d.info.MD5 != zero {
			var sum [16]byte
			copy(sum[:], d.md5.Sum(nil))
			if sum != d.info.MD5 {
				d.err = flac.ErrMD5Mismatch
				return d.err
			}
		} else if d.info.TotalSamples != 0 && d.decoded < d.info.TotalSamples {
			d.err = flac.ErrTruncatedStream // inter-frame cut on a zero-MD5 stream
			return d.err
		}
	}
	return io.EOF
}

// Read fills p with interleaved little-endian PCM at OutputBitDepth.
func (d *Decoder) Read(p []byte) (int, error) {
	if len(p) == 0 {
		// Per io.Reader, a zero-length read returns immediately; do not decode
		// a frame just to copy nothing.
		return 0, nil
	}
	if d.err != nil {
		return 0, d.err
	}
	for len(d.pending) == 0 {
		if err := d.decodeNextFrame(); err != nil {
			return 0, err
		}
	}
	n := copy(p, d.pending)
	d.pending = d.pending[n:]
	return n, nil
}

// WriteTo drains all decoded PCM into w.
func (d *Decoder) WriteTo(w io.Writer) (int64, error) {
	if d.err != nil {
		return 0, d.err
	}
	var total int64
	if len(d.pending) > 0 {
		n, err := w.Write(d.pending)
		total += int64(n)
		d.pending = d.pending[n:]
		if err != nil {
			return total, err
		}
	}
	for {
		err := d.decodeNextFrame()
		if errors.Is(err, io.EOF) {
			return total, nil
		}
		if err != nil {
			return total, err
		}
		n, werr := w.Write(d.pending)
		total += int64(n)
		d.pending = d.pending[n:]
		if werr != nil {
			return total, werr
		}
	}
}

// appendPacked appends the frame's interleaved little-endian PCM to dst. It grows
// dst once to the exact size and writes by index, so a warmed-up reused buffer
// packs each frame with no further allocation or per-byte append overhead.
func appendPacked(dst []byte, fr *frame.Frame, bytesPS int) []byte {
	nch := len(fr.Channels)
	oldLen := len(dst)
	newLen := oldLen + fr.BlockSize*nch*bytesPS
	if cap(dst) < newLen {
		grown := make([]byte, newLen)
		copy(grown, dst)
		dst = grown
	} else {
		dst = dst[:newLen]
	}
	idx := oldLen
	// Specialize on the byte width (1..4 for all FLAC bit depths) so the inner
	// loop and variable shift drop out of the per-sample hot path.
	switch bytesPS {
	case 1:
		for i := range fr.BlockSize {
			for ch := range nch {
				dst[idx] = byte(fr.Channels[ch][i])
				idx++
			}
		}
	case 2:
		// Mono takes the widened stores in pack.go, stereo a simd kernel, and other
		// channel counts the scalar store. All of them drop the bits above the sample
		// width, so the bytes are the same on all hosts.
		switch nch {
		case 1:
			// The helper fills dst[idx:] for the whole block; idx is not read again.
			packLE16Mono(dst[idx:], fr.Channels[0], fr.BlockSize)
		case 2:
			simdi32.Interleave2Int16LE(dst[idx:], fr.Channels[0], fr.Channels[1])
		default:
			for i := range fr.BlockSize {
				for ch := range nch {
					v := uint16(fr.Channels[ch][i])
					dst[idx] = byte(v)
					dst[idx+1] = byte(v >> 8)
					idx += 2
				}
			}
		}
	case 3:
		// As in the 16-bit case.
		switch nch {
		case 1:
			packLE24Mono(dst[idx:], fr.Channels[0], fr.BlockSize)
		case 2:
			simdi32.Interleave2Int24LE(dst[idx:], fr.Channels[0], fr.Channels[1])
		default:
			for i := range fr.BlockSize {
				for ch := range nch {
					v := uint32(fr.Channels[ch][i])
					dst[idx] = byte(v)
					dst[idx+1] = byte(v >> 8)
					dst[idx+2] = byte(v >> 16)
					idx += 3
				}
			}
		}
	case 4:
		for i := range fr.BlockSize {
			for ch := range nch {
				v := uint32(fr.Channels[ch][i])
				dst[idx] = byte(v)
				dst[idx+1] = byte(v >> 8)
				dst[idx+2] = byte(v >> 16)
				dst[idx+3] = byte(v >> 24)
				idx += 4
			}
		}
	default:
		for i := range fr.BlockSize {
			for ch := range nch {
				v := uint32(fr.Channels[ch][i])
				for b := range bytesPS {
					dst[idx] = byte(v >> (uint(b) * 8))
					idx++
				}
			}
		}
	}
	return dst
}
