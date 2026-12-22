package main

import (
	"bytes"
	"crypto/sha256"
	_ "embed"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"time"

	"github.com/tphakala/go-flac/pcm"
)

// maxLevel is the highest compression level; every clip is measured at 0..maxLevel.
const maxLevel = 8

// clip is a block of PCM and its format.
type clip struct {
	name     string
	rate     int
	bits     int
	channels int
	pcm      []byte // interleaved little-endian
}

// codec is an encoder and decoder pair working on whole buffers.
type codec struct {
	name   string
	encode func(in *clip, level int) ([]byte, error)
	decode func(in *clip, stream []byte) ([]byte, error)
}

var goFLAC = codec{
	name: "go-flac",
	encode: func(in *clip, level int) ([]byte, error) {
		var out memFile
		err := pcm.EncodeInterleaved(&out, in.config(level), in.pcm)
		return out.data, err
	},
	decode: func(_ *clip, stream []byte) ([]byte, error) {
		out, _, err := pcm.DecodeInterleavedLimit(bytes.NewReader(stream), 0)
		return out, err
	},
}

func (in *clip) config(level int) pcm.Config {
	return pcm.Config{SampleRate: in.rate, BitDepth: in.bits, Channels: in.channels, CompressionLevel: level}
}

// memFile is an in-memory io.WriteSeeker. The encoder patches the frame sizes into
// its header only when the sink can seek, as a file can.
type memFile struct {
	data []byte
	pos  int
}

func (f *memFile) Write(p []byte) (int, error) {
	n := copy(f.data[f.pos:], p)
	f.data = append(f.data, p[n:]...)
	f.pos += len(p)
	return len(p), nil
}

func (f *memFile) Seek(offset int64, whence int) (int64, error) {
	switch whence {
	case io.SeekCurrent:
		offset += int64(f.pos)
	case io.SeekEnd:
		offset += int64(len(f.data))
	}
	f.pos = int(offset)
	return offset, nil
}

// errNotBitExact reports a decode that does not reproduce the input.
var errNotBitExact = errors.New("decoded audio differs from the input")

// measure encodes in at level, decodes the result and checks it against the input.
func (c *codec) measure(in *clip, level int) (stream []byte, encode, decode time.Duration, err error) {
	start := time.Now()
	stream, err = c.encode(in, level)
	encode = time.Since(start)
	if err != nil {
		return nil, 0, 0, fmt.Errorf("%s: encode %s at level %d: %w", c.name, in.name, level, err)
	}
	start = time.Now()
	out, err := c.decode(in, stream)
	decode = time.Since(start)
	if err != nil {
		return nil, 0, 0, fmt.Errorf("%s: decode %s at level %d: %w", c.name, in.name, level, err)
	}
	if !bytes.Equal(out, in.pcm) {
		return nil, 0, 0, fmt.Errorf("%s: %s at level %d: %w", c.name, in.name, level, errNotBitExact)
	}
	return stream, encode, decode, nil
}

//go:embed testdata/baseline.json
var baselineJSON []byte

// encoded identifies one encoder output. The size is what a change in compression
// is judged by; the hash catches a change that leaves the size alone, such as a tie
// between two Rice parameters going the other way.
type encoded struct {
	Bytes  int    `json:"bytes"`
	SHA256 string `json:"sha256"`
}

func summarize(stream []byte) encoded {
	sum := sha256.Sum256(stream)
	return encoded{Bytes: len(stream), SHA256: hex.EncodeToString(sum[:])}
}

func loadBaseline() (map[string]encoded, error) {
	var b map[string]encoded
	if err := json.Unmarshal(baselineJSON, &b); err != nil {
		return nil, fmt.Errorf("testdata/baseline.json: %w", err)
	}
	return b, nil
}

func caseKey(name string, level int) string { return fmt.Sprintf("%s/L%d", name, level) }

// change returns how much got differs from want, in percent.
func change(got, want int) float64 { return 100 * (float64(got)/float64(want) - 1) }
