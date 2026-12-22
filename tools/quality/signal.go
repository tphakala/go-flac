package main

// The corpus is synthetic and built from integer arithmetic only. Encoded sizes
// are compared exactly, so the input must be the same on every platform, and
// math.Sin rounds differently on arm64 than on amd64.

const (
	// blockSize is the encoder's fixed block size. The signals place their features
	// relative to it.
	blockSize = 4096
	// gateFrames is the length of a corpus clip: three full blocks and a short last
	// one. 1000 is divisible by 8, so the short block still has a partition search.
	gateFrames = 3*blockSize + 1000
)

// signal is one corpus entry. sample returns frame i of channel c at 32-bit full
// scale, as a pure function of its arguments, so a clip of any length starts with
// the same audio.
type signal struct {
	name     string // the waveform, bits per sample and channels
	rate     int
	bits     int
	channels int
	zeroBits int // low bits cleared after scaling, as in 16-bit audio stored in 24 bits
	sample   func(i, c int) int64
}

// corpus is the gate's signal set. Every waveform is there for the encoder decisions
// noted beside it, on the 32-bit integer path (up to 24 bits) and on the 64-bit one.
// Together the entries cover 8, 16 and 24 bits in mono, stereo and three channels,
// 32 bits likewise, and depths that do not fill their bytes.
var corpus = []signal{
	{"tone-8x3", 44100, 8, 3, 0, tone}, // LPC order and precision
	{"tone-16x1", 44100, 16, 1, 0, tone},
	{"tone-16x3", 44100, 16, 3, 0, tone},
	{"tone-32x1", 192000, 32, 1, 0, tone},
	{"tone-32x3", 192000, 32, 3, 0, tone},
	{"hiss-20x1", 48000, 20, 1, 0, hiss}, // fixed predictor order, ties between partition orders
	{"hiss-24x1", 48000, 24, 1, 0, hiss},
	{"hiss-32x1", 192000, 32, 1, 0, hiss},
	{"pan-16x2", 44100, 16, 2, 0, pan}, // stereo mode, and ties between modes
	{"pan-24x2", 48000, 24, 2, 0, pan}, // the side channel needs 25 bits here
	{"pan-32x2", 192000, 32, 2, 0, pan},
	{"burst-8x2", 44100, 8, 2, 0, burst}, // Rice partition order, escapes, ties between parameters
	{"burst-16x2", 44100, 16, 2, 0, burst},
	{"burst-24x3", 48000, 24, 3, 0, burst},
	{"burst-32x1", 192000, 32, 1, 0, burst},
	{"padded-24x2", 96000, 24, 2, 8, tone}, // wasted bits
	{"padded-25x2", 96000, 25, 2, 8, tone},
	{"steady-16x2", 44100, 16, 2, 0, steady}, // constant subframes, silent and not
	{"steady-32x1", 192000, 32, 1, 0, steady},
	{"noise-8x1", 44100, 8, 1, 0, white}, // verbatim subframes
	{"noise-24x2", 96000, 24, 2, 0, white},
	{"noise-28x1", 96000, 28, 1, 0, white},
}

// clip renders the first frames of s as interleaved little-endian PCM.
func (s *signal) clip(frames int) *clip {
	bytesPS := (s.bits + 7) / 8
	pcm := make([]byte, 0, frames*s.channels*bytesPS)
	for i := range frames {
		for c := range s.channels {
			v := s.sample(i, c) >> (32 - s.bits) >> s.zeroBits << s.zeroBits
			for b := range bytesPS {
				pcm = append(pcm, byte(v>>(8*b)))
			}
		}
	}
	return &clip{name: s.name, rate: s.rate, bits: s.bits, channels: s.channels, pcm: pcm}
}

// noise returns white noise at full scale. It is splitmix64 of key rather than a
// running generator, so channels that use the same key share the same noise.
func noise(key int) int64 {
	x := (uint64(key) + 1) * 0x9E3779B97F4A7C15
	x = (x ^ x>>30) * 0xBF58476D1CE4E5B9
	x = (x ^ x>>27) * 0x94D049BB133111EB
	return int64(int32(x >> 32))
}

// wave returns a parabolic approximation of a full-scale sine, where the 32-bit
// phase covers one period.
func wave(phase uint32) int64 {
	x := int64(int32(phase))
	return x * (1<<31 - max(x, -x)) >> 29
}

// chord returns four partials, enough poles that a higher LPC order pays off.
func chord(i int) int64 {
	n := uint32(i)
	return wave(n*39370534)>>2 + wave(n*98784247)>>3 + wave(n*211822532)>>4 + wave(n*512345678)>>5
}

// tone is the chord over a quiet noise floor, slightly softer in each next channel.
func tone(i, c int) int64 {
	v := chord(i)
	return v - int64(c)*(v>>4) + noise(4*i+c)>>13
}

// hiss is a tone whose noise drops with every block, which makes fixed
// predictors of order 1, 2, 3 and 4 the cheapest in turn.
func hiss(i, c int) int64 {
	drop := [4]int{4, 6, 10, 31}
	return wave(uint32(i)<<27)>>1 + noise(4*i+c)>>drop[i/blockSize%4]
}

// pan is a stereo chord with noise in the right channel, then in the left, then with
// the chord in opposite phase and the noise in both, one block each. That makes
// left/side, right/side and mid/side the cheapest mode in turn; in the last one the
// side channel is loud and needs LPC. The short last block has identical channels,
// where the three cost the same and the encoder must keep its order of preference.
func pan(i, c int) int64 {
	v, n := chord(i), noise(i)>>10
	switch i / blockSize % 4 {
	case 0:
		return v + n*int64(c)
	case 1:
		return v + n*int64(1-c)
	case 2:
		return v*int64(1-2*c) + n
	default:
		return v
	}
}

// burst is noise that changes level every 64 samples, the smallest partition any
// level uses, so each step down in partition order costs bytes. One slot in five is
// silent, which the encoder stores as an escaped partition of zero width.
func burst(i, c int) int64 {
	shift := uint32(noise(-1-i/64)) % 20
	if shift > 15 {
		return 0
	}
	return noise(4*i+c) >> (shift + 1)
}

// steady holds one value per block, starting with silence.
func steady(i, c int) int64 { return int64(i/blockSize%4*(c+1)) << 27 }

// white is full-scale noise, which no predictor can shrink.
func white(i, c int) int64 { return noise(4*i + c) }
