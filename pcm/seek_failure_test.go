package pcm

import (
	"bytes"
	"errors"
	"io"
	"testing"

	flac "github.com/tphakala/go-flac"
	"github.com/tphakala/go-flac/internal/meta"
)

// errSourceIO is the sentinel a failingSource returns once armed.
var errSourceIO = errors.New("simulated source I/O failure")

// failingSource is an io.ReadSeeker over a fixed buffer whose Read starts returning
// errSourceIO once armed, after allowing a set number of further reads. It models a
// source (a network-backed file, a failing disk) that errors part-way through a seek,
// which an in-memory or local-file source practically never does.
type failingSource struct {
	r     *bytes.Reader
	armed bool
	allow int // reads still permitted before the failure, once armed
	reads int // Read calls made, failed ones included
}

func newFailingSource(data []byte) *failingSource {
	return &failingSource{r: bytes.NewReader(data)}
}

// arm makes the (allow+1)-th subsequent Read fail.
func (f *failingSource) arm(allow int) {
	f.armed = true
	f.allow = allow
}

func (f *failingSource) disarm() { f.armed = false }

func (f *failingSource) Read(p []byte) (int, error) {
	f.reads++
	if f.armed {
		if f.allow <= 0 {
			return 0, errSourceIO
		}
		f.allow--
	}
	return f.r.Read(p)
}

func (f *failingSource) Seek(off int64, whence int) (int64, error) { return f.r.Seek(off, whence) }

// TestSeekIOErrorInvalidatesDecoder pins the contract that a seek which fails on a
// genuine source I/O error leaves the decoder hard-failed. The seek repositions the
// shared source cursor, so the live bit reader's buffered bytes and logical position
// no longer correspond to the source. A caller that treats the seek error as
// non-fatal and reads on must get an error, never silently wrong audio.
func TestSeekIOErrorInvalidatesDecoder(t *testing.T) {
	data, _ := encodeRamp(t, 2, 16, 8*4096)
	src := newFailingSource(data)
	dec, err := NewDecoder(src)
	if err != nil {
		t.Fatalf("NewDecoder: %v", err)
	}
	// Decode a little first, so the bit reader holds a buffer and a live position
	// that the failed seek will invalidate.
	if _, err := io.ReadFull(dec, make([]byte, 64)); err != nil {
		t.Fatalf("initial read: %v", err)
	}

	// A seek point past the first frame narrows the search, and a miss there would search
	// again over the whole range. An I/O error is not such a miss.
	dec.seekPoints = []meta.SeekPoint{{SampleNumber: 1, ByteOffset: 1}}
	src.arm(0) // the seek's very first source read fails
	reads := src.reads
	if _, err := dec.SeekToSample(6 * 4096); !errors.Is(err, errSourceIO) {
		t.Fatalf("SeekToSample err = %v, want errSourceIO", err)
	}
	if n := src.reads - reads; n != 1 {
		t.Fatalf("the failed seek made %d reads, want 1 (no retry after an I/O error)", n)
	}

	// Let the source succeed again: a decoder that merely forwards live I/O errors
	// would now happily return bytes decoded from the wrong offset. Only a decoder
	// that invalidated itself still reports the failure.
	src.disarm()
	if n, err := dec.Read(make([]byte, 64)); n != 0 || !errors.Is(err, errSourceIO) {
		t.Fatalf("Read after a failed seek = (%d, %v), want (0, errSourceIO); a non-zero count "+
			"would mean audio was served from an indeterminate position", n, err)
	}
	if n, err := dec.WriteTo(io.Discard); n != 0 || !errors.Is(err, errSourceIO) {
		t.Fatalf("WriteTo after a failed seek = (%d, %v), want (0, errSourceIO); a non-zero count "+
			"would mean audio was written from an indeterminate position", n, err)
	}
}

// TestFailedSeekNeverSilentlyResumes sweeps the point at which the source starts
// failing, so every probe of a seek is covered without depending on how many reads the
// search happens to take (landing reads nothing, see TestSeekLandsWithoutReading). The
// invariant at every point: either the seek succeeds, or it fails and the decoder
// refuses to serve audio afterwards.
func TestFailedSeekNeverSilentlyResumes(t *testing.T) {
	data, _ := encodeRamp(t, 2, 16, 8*4096)
	for allow := range 12 {
		src := newFailingSource(data)
		dec, err := NewDecoder(src)
		if err != nil {
			t.Fatalf("allow=%d: NewDecoder: %v", allow, err)
		}
		if _, err := io.ReadFull(dec, make([]byte, 64)); err != nil {
			t.Fatalf("allow=%d: initial read: %v", allow, err)
		}

		src.arm(allow)
		_, seekErr := dec.SeekToSample(6 * 4096)
		src.disarm()
		if seekErr == nil {
			continue // the seek completed before the failure point; nothing to assert
		}

		if n, err := dec.Read(make([]byte, 64)); n != 0 || !errors.Is(err, errSourceIO) {
			t.Errorf("allow=%d: Read after seek error %v returned (%d, %v), want (0, errSourceIO); "+
				"a failed seek must not leave the decoder silently readable, and it must report "+
				"the failure rather than any number of bytes from an indeterminate position",
				allow, seekErr, n, err)
		}
	}
}

// TestSeekToEndAfterFailedSeek covers the one recovery path that clears the sticky
// error without rebuilding the bit reader: seeking at or past TotalSamples positions
// at end-of-stream directly. The next read must report a clean io.EOF rather than
// touching the reader the failed seek dropped.
func TestSeekToEndAfterFailedSeek(t *testing.T) {
	data, total := encodeRamp(t, 2, 16, 8*4096)
	src := newFailingSource(data)
	dec, err := NewDecoder(src)
	if err != nil {
		t.Fatalf("NewDecoder: %v", err)
	}
	src.arm(0)
	if _, err := dec.SeekToSample(6 * 4096); !errors.Is(err, errSourceIO) {
		t.Fatalf("SeekToSample err = %v, want errSourceIO", err)
	}
	src.disarm()

	landed, err := dec.SeekToSample(int64(total))
	if err != nil {
		t.Fatalf("SeekToSample to end after a failed seek: %v", err)
	}
	if landed != int64(total) {
		t.Errorf("landed at %d, want the total sample count %d", landed, total)
	}
	if n, err := dec.Read(make([]byte, 64)); n != 0 || !errors.Is(err, io.EOF) {
		t.Errorf("Read at end-of-stream = (%d, %v), want (0, io.EOF)", n, err)
	}
}

// TestSeekRecoversAfterFailedSeek checks that invalidation is not permanent: a
// caller that retries the seek on a healthy source gets a working decoder back,
// so the hard-fail state is recoverable rather than a one-way trip.
func TestSeekRecoversAfterFailedSeek(t *testing.T) {
	data, total := encodeRamp(t, 2, 16, 8*4096)
	src := newFailingSource(data)
	dec, err := NewDecoder(src)
	if err != nil {
		t.Fatalf("NewDecoder: %v", err)
	}
	src.arm(0)
	if _, err := dec.SeekToSample(6 * 4096); !errors.Is(err, errSourceIO) {
		t.Fatalf("SeekToSample err = %v, want errSourceIO", err)
	}
	src.disarm()

	const target = 4 * 4096
	landed, err := dec.SeekToSample(target)
	if err != nil {
		t.Fatalf("retried SeekToSample: %v", err)
	}
	if landed != target {
		t.Fatalf("retried SeekToSample landed at %d, want %d", landed, target)
	}

	// The recovered decoder must produce exactly the tail the reference does.
	got, err := io.ReadAll(dec)
	if err != nil {
		t.Fatalf("read after recovery: %v", err)
	}
	ref, err := NewDecoder(bytes.NewReader(data))
	if err != nil {
		t.Fatalf("reference NewDecoder: %v", err)
	}
	if _, err := ref.SeekToSample(target); err != nil {
		t.Fatalf("reference SeekToSample: %v", err)
	}
	want, err := io.ReadAll(ref)
	if err != nil {
		t.Fatalf("reference read: %v", err)
	}
	if !bytes.Equal(got, want) {
		t.Errorf("recovered decoder produced %d bytes, want %d identical bytes (total samples %d)",
			len(got), len(want), total)
	}
}

// TestSeekLandsWithoutReading pins that a seek delivers the frame its search decoded
// instead of reading it again. A second read could return other bytes than the search
// accepted: a source that shrank in between gave a bare, sticky io.EOF, which
// io.ReadAll reports as success, and a shorter frame there sliced out of range.
func TestSeekLandsWithoutReading(t *testing.T) {
	data, _ := encodeRamp(t, 2, 16, 2*4096)
	src := newFailingSource(data)
	dec := mustDecoder(t, src)
	const target = 5
	src.arm(1) // the stream fits one probe; any read after it fails
	landed, err := dec.SeekToSample(target)
	if err != nil || landed != target {
		t.Fatalf("SeekToSample(%d) = (%d, %v), want (%d, nil)", target, landed, err, target)
	}
	src.disarm()
	got, err := io.ReadAll(dec)
	if want := rawRamp(2, 16, 2*4096)[target*4:]; err != nil || !bytes.Equal(got, want) {
		t.Fatalf("read on = (%d bytes, %v), want the %d bytes from sample %d", len(got), err, len(want), target)
	}
}

// TestSeekSourceLengthChanged pins that a seek goes by the source length measured when
// the decoder was built. A source that shrank since then reports the missing frame, not
// a bare io.EOF, which io.ReadAll takes for success; one that grew is not followed.
func TestSeekSourceLengthChanged(t *testing.T) {
	const samples = 3 * 4096
	full, _ := encodeRamp(t, 2, 16, samples)
	cut := truncateAtFrameBoundary(t, full, 2)
	for _, c := range []struct {
		name       string
		built, now []byte
	}{
		{"shrank", full, cut},
		{"grew", cut, full},
	} {
		t.Run(c.name, func(t *testing.T) {
			src := bytes.NewReader(c.built)
			dec := mustDecoder(t, src)
			src.Reset(c.now)
			if landed, err := dec.SeekToSample(samples - 1); !errors.Is(err, flac.ErrTruncatedStream) {
				t.Fatalf("SeekToSample = (%d, %v), want ErrTruncatedStream", landed, err)
			}
		})
	}
}

// TestSeekReadsReplacedSource pins that a seek searches the bytes the source holds now,
// not those an earlier seek on the same decoder read.
func TestSeekReadsReplacedSource(t *testing.T) {
	const target = 5 * rangeFrameSamples
	src := bytes.NewReader(smallFrameStream(t, 10, 0, 1))
	dec := mustDecoder(t, src)
	for _, value := range []int32{1, 2} {
		src.Reset(smallFrameStream(t, 10, 0, value))
		if landed, err := dec.SeekToSample(target); err != nil || landed != target {
			t.Fatalf("SeekToSample(%d) = (%d, %v), want (%d, nil)", target, landed, err, target)
		}
		if got := readChan0(t, dec, 1, 16); got != value {
			t.Fatalf("sample %d = %d, want %d from the current source", target, got, value)
		}
	}
}
