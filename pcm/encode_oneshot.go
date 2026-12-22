package pcm

import (
	"context"
	"errors"
	"fmt"
	"io"
	"slices"
	"sync"
)

// encoderPool recycles Encoders for EncodeInterleaved so back-to-back one-shot
// encodes of the same shape reuse the large internal buffers (the frame workspace
// and per-channel block buffers) instead of re-allocating them. encodeInterleaved
// prepares the encoder afresh before any encoding, so a recycled encoder never
// carries state from a prior call, finished or canceled.
var encoderPool = sync.Pool{New: func() any { return new(Encoder) }}

// EncodeInterleaved encodes a complete interleaved little-endian PCM buffer to a
// FLAC stream on w in a single call. Because it receives the whole buffer, it
// finalizes STREAMINFO total_samples and MD5 for any io.Writer, seekable or not:
// total_samples is derived from len(pcm) and MD5 is hashed up front, so an
// in-memory sink (bytes.Buffer, io.Pipe) gets the same duration and MD5 as a
// file-based encode with no io.WriteSeeker and no temp-file round trip. The
// min/max block and frame sizes still require a seekable sink (they are not
// knowable until the frames are encoded); on a non-seekable sink they keep their
// spec-legal "unknown" sentinels. It centralizes the NewEncoder/Write/Close
// finalization sequence so callers that already hold a full PCM buffer do not have
// to reimplement it (and cannot get the Close patch-back step subtly wrong).
//
// pcm must hold a whole number of inter-channel samples for cfg; a trailing
// partial sample yields an error before any sink write. Any Config.TotalSamples
// set by the caller is ignored: the buffer length is the authoritative sample
// count. The encoder is drawn from an internal pool and returned on completion, so
// repeated calls of a constant shape are allocation-light. EncodeInterleaved is
// safe for concurrent use. It cannot be canceled; EncodeInterleavedContext is the
// cancellable form.
func EncodeInterleaved(w io.Writer, cfg Config, pcm []byte) error {
	return EncodeInterleavedContext(context.Background(), w, cfg, pcm)
}

// EncodeInterleavedContext is EncodeInterleaved with cancellation. It checks ctx
// before hashing each 4096-sample block for the STREAMINFO MD5 (none are hashed with
// Config.SkipMD5), before writing the header, before encoding each block, and before
// closing the stream. A cancel is therefore seen within about one block of work, plus
// any Write to w in progress, which ctx does not interrupt. Close still encodes a
// final short block after the last check and, on an io.WriteSeeker, patches the
// header.
//
// On cancellation it returns an error wrapping ctx.Err(), so errors.Is matches
// context.Canceled or context.DeadlineExceeded, and writes nothing more to w. A call
// whose ctx is already done writes nothing. The stream is written to w as it is
// encoded, so a later cancel can leave the start of a stream there: a header that
// declares the full length, not yet patched on an io.WriteSeeker, and the whole
// frames completed so far. Decoder, reading from the start, and flac -t reject it if
// frames are missing, but not every player does, so the caller should discard it. A
// cancel that lands after the last check is not reported: the stream on w is then
// complete and the call returns nil. On a plain io.Writer a stream of whole blocks,
// or of none, is complete before it is closed, so the check before closing is skipped
// there.
//
// A bad Config, a pcm length that is not a whole number of samples, a nil w and a
// nil ctx are reported before ctx is consulted.
func EncodeInterleavedContext(ctx context.Context, w io.Writer, cfg Config, pcm []byte) error {
	enc := encoderPool.Get().(*Encoder)
	defer encoderPool.Put(enc)
	return encodeInterleaved(ctx, enc, w, cfg, pcm)
}

// checkCanceled returns nil while ctx is live, and its error with the package prefix
// once it is done.
func checkCanceled(ctx context.Context) error {
	if err := ctx.Err(); err != nil {
		return fmt.Errorf("go-flac/pcm: encode canceled: %w", err)
	}
	return nil
}

// encodeInterleaved runs the one-shot on enc, which the caller owns: a pooled Encoder
// in production, a known one in tests. It hashes and encodes one block at a time so
// ctx is checked at block granularity. Whole blocks take Write's no-copy path and the
// final short one lands in leftover for Close, so the output equals a single Write of
// pcm. A cancel returns without Close, which would encode the leftover; the next
// prepare clears the state it leaves in enc.
func encodeInterleaved(ctx context.Context, enc *Encoder, w io.Writer, cfg Config, pcm []byte) error {
	const op = "EncodeInterleaved" // for both exported forms

	// Drop every reference to the caller's values so an idle pooled encoder does not
	// pin them. The rest of cfg stays: the next prepare compares its channel count to
	// decide whether the large buffers can be reused.
	defer func() {
		enc.w, enc.ws = nil, nil
		enc.cfg.Tags, enc.cfg.Vendor = nil, ""
	}()

	// Derive total_samples from the whole buffer so a non-seekable sink still gets a
	// finalized header. Guard against an invalid shape (bad Channels/BitDepth) so the
	// division is safe; prepare below returns the canonical config error for it.
	bytesPS := (cfg.BitDepth + 7) / 8
	if frameLen := bytesPS * cfg.Channels; frameLen > 0 {
		if len(pcm)%frameLen != 0 {
			return fmt.Errorf("go-flac/pcm: %s: %d bytes is not a whole number of %d-byte samples", op, len(pcm), frameLen)
		}
		total := uint64(len(pcm) / frameLen)
		if total > maxTotalSamples {
			return fmt.Errorf("go-flac/pcm: %s: %d samples exceeds the FLAC maximum of 2^36-1", op, total)
		}
		// The buffer is the authoritative source, so overwrite any caller-set value
		// before prepare validates it. cfg is a by-value copy, so this never touches the
		// caller's struct.
		cfg.TotalSamples = total
	}

	vcBody, err := enc.prepare(op, w, cfg)
	if err != nil {
		return err
	}
	if ctx == nil {
		return errors.New("go-flac/pcm: nil context")
	}

	blockBytes := encoderBlockSize * enc.frameLen
	if !cfg.SkipMD5 {
		// Hash the whole input before the header goes out, so a non-seekable sink gets
		// the MD5 too; the encoder then skips its per-frame hashing. Doing it even for an
		// empty buffer keeps a non-seekable encode's MD5 the same as a seekable one's.
		// Sum appends into enc.si.MD5 in place, which avoids an allocation.
		for block := range slices.Chunk(pcm, blockBytes) {
			if err := checkCanceled(ctx); err != nil {
				return err
			}
			enc.md5.Write(block)
		}
		enc.md5.Sum(enc.si.MD5[:0])
		enc.skipHash = true
	}

	if err := checkCanceled(ctx); err != nil {
		return err
	}
	if err := enc.writeInitialMetadata(op, vcBody); err != nil {
		return err
	}
	for block := range slices.Chunk(pcm, blockBytes) {
		if err := checkCanceled(ctx); err != nil {
			return err
		}
		if _, err := enc.Write(block); err != nil {
			return err
		}
	}
	// With no short block pending and no header to patch, the stream on w is already
	// complete, so a cancel seen now would be reported for a finished encode.
	if len(enc.leftover) > 0 || enc.ws != nil {
		if err := checkCanceled(ctx); err != nil {
			return err
		}
	}
	return enc.Close()
}
