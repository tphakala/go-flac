package meta

import (
	"bytes"
	"testing"

	"github.com/tphakala/go-flac/internal/bitio"
)

func FuzzReadMetadata(f *testing.F) {
	f.Add([]byte("fLaC"))
	f.Add(buildStreamInfoOnly(4096, 4096, 44100, 2, 16, 0, [16]byte{}))
	comments := EncodeVorbisComment("v", []string{"ALBUM=B", ""})
	f.Add(streamWithBlock(TypeVorbisComment, len(comments), comments))
	points := EncodeSeekPoints([]SeekPoint{{SampleNumber: 4096, ByteOffset: 9001, FrameSamples: 4096}})
	f.Add(streamWithBlock(TypeSeekTable, len(points), points))
	f.Fuzz(func(t *testing.T, data []byte) {
		br := bitio.NewReader(bytes.NewReader(data))
		sm, _ := ReadMetadata(br) // must never panic
		_ = sm.Comments.Tags()    // nor must this
	})
}
