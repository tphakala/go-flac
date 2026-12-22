// Command quality reports how well go-flac compresses and how fast it runs. It
// prints Markdown: the compression ratio of every corpus signal at every level
// against the committed baseline, then ratio, encode speed and decode speed on a
// longer clip, next to flac and ffmpeg when they are installed. TestBaseline in this
// package gates the encoded size and bytes. Speed is not gated, since it depends on
// the machine.
//
// Usage:
//
//	go run ./tools/quality [-json report.json] [recording.flac ...]
//
// Recordings replace the synthetic clip in the second part.
package main

import (
	"bytes"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"strconv"
	"strings"
	"time"

	"github.com/tphakala/go-flac/internal/bitio"
	"github.com/tphakala/go-flac/internal/meta"
	"github.com/tphakala/go-flac/pcm"
)

// speedSeconds is the length of the synthetic speed clip. It must be long enough
// that starting flac or ffmpeg is a small part of their time.
const speedSeconds = 120

// row is one measurement in the report. For corpus signals, Bytes and Ratio count the
// whole stream and Baseline is set. For the longer clips they count the audio frames
// only, and the speeds are set.
type row struct {
	Encoder    string  `json:"encoder"`
	Clip       string  `json:"clip"`
	Level      int     `json:"level"`
	Ratio      float64 `json:"ratio"`
	Bytes      int     `json:"bytes"`
	Baseline   int     `json:"baseline_bytes,omitempty"`
	EncodeMBps float64 `json:"encode_mb_per_s,omitempty"`
	DecodeMBps float64 `json:"decode_mb_per_s,omitempty"`
	Error      string  `json:"error,omitempty"`
}

type report struct {
	Platform string `json:"platform"`
	Rows     []row  `json:"rows"`
}

func main() {
	jsonPath := flag.String("json", "", "also write the report as JSON to this `file`")
	flag.Parse()
	if err := run(os.Stdout, *jsonPath, flag.Args()); err != nil {
		fmt.Fprintln(os.Stderr, "quality:", err)
		os.Exit(1)
	}
}

// run prints the report. When a part fails, the tables before it are printed as well
// as the error returned.
func run(out io.Writer, jsonPath string, recordings []string) error {
	var md bytes.Buffer
	err := build(&md, jsonPath, recordings)
	_, werr := md.WriteTo(out)
	return errors.Join(err, werr)
}

// build writes the Markdown to md and, when jsonPath is set, the JSON to that file.
func build(md *bytes.Buffer, jsonPath string, recordings []string) error {
	rep := report{Platform: fmt.Sprintf("%s %s/%s", runtime.Version(), runtime.GOOS, runtime.GOARCH)}
	fmt.Fprintf(md, "# go-flac compression and speed\n\n%s\n\n", rep.Platform)
	rows, err := corpusTable(md)
	if err != nil {
		return err
	}
	rep.Rows = rows
	clips, err := speedClips(recordings)
	if err != nil {
		return err
	}
	for _, in := range clips {
		rows, err := speedTable(md, in)
		if err != nil {
			return err
		}
		rep.Rows = append(rep.Rows, rows...)
	}
	if jsonPath != "" {
		js, err := json.MarshalIndent(rep, "", "  ")
		if err != nil {
			return err
		}
		if err := os.WriteFile(jsonPath, append(js, '\n'), 0o644); err != nil {
			return err
		}
	}
	return nil
}

// corpusTable prints the ratio of every corpus signal at every level, with the
// change from the baseline where there is one.
func corpusTable(md *bytes.Buffer) ([]row, error) {
	base, err := loadBaseline()
	if err != nil {
		return nil, err
	}
	fmt.Fprint(md, "## Encoded size over PCM size, by signal and level\n\nA percentage is the change in size from the committed baseline, \"bytes\" a change that keeps the size, and \"new\" a signal without a baseline.\n\n| Signal |")
	for level := range maxLevel + 1 {
		fmt.Fprintf(md, " L%d |", level)
	}
	fmt.Fprint(md, "\n| --- |", strings.Repeat(" ---: |", maxLevel+1), "\n")
	var rows []row
	for i := range corpus {
		in := corpus[i].clip(gateFrames)
		fmt.Fprintf(md, "| %s |", in.name)
		for level := range maxLevel + 1 {
			stream, _, _, err := goFLAC.measure(in, level)
			if err != nil {
				return nil, err
			}
			got, want := summarize(stream), base[caseKey(in.name, level)]
			r := row{Encoder: goFLAC.name, Clip: in.name, Level: level, Ratio: in.ratio(got.Bytes), Bytes: got.Bytes, Baseline: want.Bytes}
			rows = append(rows, r)
			fmt.Fprintf(md, " %.4f", r.Ratio)
			switch {
			case want.Bytes == 0:
				fmt.Fprint(md, " (new)")
			case got.Bytes != want.Bytes:
				fmt.Fprintf(md, " (%+.2f%%)", change(got.Bytes, want.Bytes))
			case got.SHA256 != want.SHA256:
				fmt.Fprint(md, " (bytes)")
			}
			fmt.Fprint(md, " |")
		}
		fmt.Fprintln(md)
	}
	return rows, nil
}

// ratio returns size as a fraction of the PCM size.
func (in *clip) ratio(size int) float64 { return float64(size) / float64(len(in.pcm)) }

// speedClips decodes the recordings, or returns the synthetic clip without any.
func speedClips(recordings []string) ([]*clip, error) {
	if len(recordings) == 0 {
		s := signal{"synthetic stereo", 48000, 16, 2, 0, pan}
		return []*clip{s.clip(speedSeconds * s.rate)}, nil
	}
	clips := make([]*clip, 0, len(recordings))
	for _, path := range recordings {
		f, err := os.Open(path)
		if err != nil {
			return nil, err
		}
		data, info, err := pcm.DecodeInterleaved(f)
		_ = f.Close()
		if err != nil {
			return nil, fmt.Errorf("%s: %w", path, err)
		}
		if len(data) == 0 {
			return nil, fmt.Errorf("%s: no audio samples", path)
		}
		clips = append(clips, &clip{name: filepath.Base(path), rate: info.SampleRate, bits: info.BitDepth, channels: info.Channels, pcm: data})
	}
	return clips, nil
}

// speedTable measures in with go-flac and the installed reference encoders. A
// reference that fails is reported in its cells and never fails the run.
func speedTable(md *bytes.Buffer, in *clip) ([]row, error) {
	mb := float64(len(in.pcm)) / 1e6
	fmt.Fprintf(md, "\n## %s (%.0f MB, %d-bit, %d channels)\n\nEach cell is ratio, encode MB/s, decode MB/s, single-threaded. flac and ffmpeg include process start and pipe I/O.\n\n| Level |", in.name, mb, in.bits, in.channels)
	codecs := []codec{goFLAC}
	for _, c := range []codec{libFLAC, ffmpeg} {
		if _, err := exec.LookPath(c.name); err == nil {
			codecs = append(codecs, c)
		}
	}
	for i := range codecs {
		fmt.Fprintf(md, " %s |", codecs[i].name)
	}
	fmt.Fprint(md, "\n| ---: |", strings.Repeat(" --- |", len(codecs)), "\n")
	var rows []row
	for level := range maxLevel + 1 {
		fmt.Fprintf(md, "| %d |", level)
		for i := range codecs {
			r := row{Encoder: codecs[i].name, Clip: in.name, Level: level}
			stream, enc, dec, err := codecs[i].measure(in, level)
			if err == nil {
				r.Bytes, err = audioBytes(stream)
			}
			switch {
			case err == nil:
				r.Ratio = in.ratio(r.Bytes)
				// A coarse clock can measure zero, and JSON has no infinity.
				r.EncodeMBps = mb / max(enc, time.Microsecond).Seconds()
				r.DecodeMBps = mb / max(dec, time.Microsecond).Seconds()
				fmt.Fprintf(md, " %.4f, %.0f, %.0f |", r.Ratio, r.EncodeMBps, r.DecodeMBps)
			case r.Encoder == goFLAC.name:
				return nil, err
			default:
				r.Error = err.Error()
				fmt.Fprint(md, " failed |")
				fmt.Fprintln(os.Stderr, "quality:", err)
			}
			rows = append(rows, r)
		}
		fmt.Fprintln(md)
	}
	return rows, nil
}

// audioBytes returns the size of a FLAC stream without its metadata, since ffmpeg
// adds 8 KiB of padding and every encoder its own vendor string.
func audioBytes(stream []byte) (int, error) {
	br := bitio.NewReader(bytes.NewReader(stream))
	if _, err := meta.ReadMetadata(br); err != nil {
		return 0, err
	}
	return len(stream) - int(br.BytesRead()), nil
}

var libFLAC = codec{
	name: "flac",
	encode: func(in *clip, level int) ([]byte, error) {
		return pipe(in.pcm, "flac", "-"+strconv.Itoa(level), "--silent", "--no-padding", "--no-seektable",
			"--force-raw-format", "--endian=little", "--sign=signed", "--bps="+strconv.Itoa(in.bits),
			"--channels="+strconv.Itoa(in.channels), "--sample-rate="+strconv.Itoa(in.rate), "-c", "-")
	},
	decode: func(_ *clip, stream []byte) ([]byte, error) {
		return pipe(stream, "flac", "-d", "--silent", "--force-raw-format", "--endian=little", "--sign=signed", "-c", "-")
	},
}

var ffmpeg = codec{
	name: "ffmpeg",
	encode: func(in *clip, level int) ([]byte, error) {
		return pipe(in.pcm, "ffmpeg", "-loglevel", "error", "-f", rawFormat(in), "-ar", strconv.Itoa(in.rate), "-ac", strconv.Itoa(in.channels), "-i", "-",
			"-threads", "1", "-c:a", "flac", "-compression_level", strconv.Itoa(level), "-f", "flac", "-")
	},
	decode: func(in *clip, stream []byte) ([]byte, error) {
		return pipe(stream, "ffmpeg", "-loglevel", "error", "-threads", "1", "-i", "-", "-f", rawFormat(in), "-")
	},
}

// rawFormat names ffmpeg's raw PCM format for in, which exists for whole bytes only.
func rawFormat(in *clip) string {
	if in.bits == 8 {
		return "s8"
	}
	return fmt.Sprintf("s%dle", in.bits)
}

// pipe runs a command with stdin on its standard input and returns its output.
func pipe(stdin []byte, name string, args ...string) ([]byte, error) {
	var out, errOut bytes.Buffer
	cmd := exec.Command(name, args...)
	cmd.Stdin, cmd.Stdout, cmd.Stderr = bytes.NewReader(stdin), &out, &errOut
	if err := cmd.Run(); err != nil {
		return nil, fmt.Errorf("%w: %s", err, bytes.TrimSpace(errOut.Bytes()))
	}
	return out.Bytes(), nil
}
