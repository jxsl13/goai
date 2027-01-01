package audio

import (
	"encoding/binary"
	"errors"
	"fmt"
	"math"
	"sync"
)

var little = binary.LittleEndian

// DecodeWAV decodes a RIFF/WAVE recording into mono 16 kHz samples. It
// accepts unsigned 8-bit and signed 16/24/32-bit PCM, and IEEE float32.
// Channels are averaged before resampling.
func DecodeWAV(data []byte) ([]float32, error) {
	return DecodeWAVInto(nil, data)
}

// DecodeWAVInto decodes a WAV recording as [DecodeWAV] does. It reuses
// dst from the beginning when capacity permits, allocating otherwise.
// Use the returned slice for the decoded length. The input must not
// overlap dst. An error can leave the destination partially written.
func DecodeWAVInto(dst []float32, data []byte) ([]float32, error) {
	if len(data) < 12 || string(data[:4]) != "RIFF" || string(data[8:12]) != "WAVE" {
		return nil, errors.New("audio: expected RIFF/WAVE")
	}
	size := int64(little.Uint32(data[4:])) + 8
	if size < 12 || size > int64(len(data)) {
		return nil, errors.New("audio: invalid RIFF size")
	}
	var format, pcm []byte
	for rest := data[12:size]; len(rest) > 0; {
		if len(rest) < 8 {
			return nil, errors.New("audio: truncated WAV chunk")
		}
		n := int64(little.Uint32(rest[4:]))
		end := 8 + n
		// Some encoders omit the pad byte on the final odd-sized chunk.
		if end < int64(len(rest)) {
			end += n % 2
		}
		if end > int64(len(rest)) {
			return nil, errors.New("audio: invalid WAV chunk length")
		}
		switch string(rest[:4]) {
		case "fmt ":
			if format != nil {
				return nil, errors.New("audio: multiple WAV formats")
			}
			format = rest[8 : 8+n]
		case "data":
			if pcm != nil {
				return nil, errors.New("audio: multiple WAV data chunks")
			}
			pcm = rest[8 : 8+n]
		}
		rest = rest[end:]
	}
	if len(format) < 16 || len(pcm) == 0 {
		return nil, errors.New("audio: missing WAV format or samples")
	}
	kind := little.Uint16(format)
	channels, rate := int(little.Uint16(format[2:])), int(little.Uint32(format[4:]))
	stride, bits := int(little.Uint16(format[12:])), int(little.Uint16(format[14:]))
	if kind == 0xfffe {
		// WAVE_FORMAT_EXTENSIBLE stores the encoding in a subtype GUID.
		const tail = "\x00\x00\x00\x00\x10\x00\x80\x00\x00\xaa\x00\x38\x9b\x71"
		if len(format) < 40 || little.Uint16(format[16:]) < 22 || int(little.Uint16(format[16:])) > len(format)-18 || string(format[26:40]) != tail {
			return nil, errors.New("audio: invalid extensible WAV format")
		}
		kind = little.Uint16(format[24:])
	}
	if !(kind == 1 && (bits == 8 || bits == 16 || bits == 24 || bits == 32) || kind == 3 && bits == 32) {
		return nil, fmt.Errorf("audio: unsupported WAV format %d with %d bits", kind, bits)
	}
	return decodePCM(dst, pcm, kind, bits, channels, rate, stride)
}

// DecodePCM16 decodes interleaved little-endian signed 16-bit PCM into
// mono 16 kHz samples. The input has no WAV header.
func DecodePCM16(data []byte, rate, channels int) ([]float32, error) {
	return DecodePCM16Into(nil, data, rate, channels)
}

// DecodePCM16Into decodes raw samples as [DecodePCM16] does. It reuses
// dst from the beginning when capacity permits, allocating otherwise.
// Use the returned slice for the decoded length. The input must not
// overlap dst. An error can leave the destination partially written.
func DecodePCM16Into(dst []float32, data []byte, rate, channels int) ([]float32, error) {
	if channels < 1 || channels > math.MaxUint16/2 {
		return nil, errors.New("audio: invalid PCM channel count")
	}
	return decodePCM(dst, data, 1, 16, channels, rate, 2*channels)
}

func decodePCM(dst []float32, pcm []byte, kind uint16, bits, channels, rate, stride int) ([]float32, error) {
	width := bits / 8
	if channels < 1 || stride != width*channels || len(pcm)%stride != 0 || !validRate(rate) {
		return nil, errors.New("audio: invalid PCM frame layout or sample rate")
	}
	n := len(pcm) / stride
	if n == 0 {
		return nil, errors.New("audio: invalid sample rate or empty input")
	}
	var mono []float32
	// Only borrow storage when resampling creates a separate result.
	if rate == SampleRate {
		mono = sampleBuffer(dst, n)
	} else if n >= 4096 && n <= 65536 {
		p, _ := pcmPool.Get().(*[65536]float32)
		if p == nil {
			p = new([65536]float32)
		}
		defer releasePCM(p, n)
		mono = p[:n]
	} else {
		mono = make([]float32, n)
	}
	if channels <= 2 {
		decodePair(mono, pcm, kind, bits, channels)
	} else {
		decodeChannels(mono, pcm, kind, bits, stride)
	}
	if kind == 3 {
		if err := checkSamples(mono); err != nil {
			return nil, err
		}
	}
	return resampleFinite(dst, mono, rate)
}

var pcmPool sync.Pool

func releasePCM(p *[65536]float32, n int) {
	clear(p[:n])
	pcmPool.Put(p)
}

// Sign-extend a packed three-byte sample and align its sign bit
// with that of an int32. The low eight bits are zero.
func pcm24(p []byte) int32 {
	return int32(p[0])<<8 | int32(p[1])<<16 | int32(p[2])<<24
}

func pcmFloat(p []byte) float64 { return float64(math.Float32frombits(little.Uint32(p))) }

func decodePair(out []float32, src []byte, kind uint16, bits, channels int) {
	var n int
	if bits == 16 {
		n = pcm16Blocks(out, src, channels)
	} else {
		n = pcmBlocks(out, src, kind, bits, channels)
	}
	out, src = out[n:], src[n*(bits/8)*channels:]
	if channels == 1 {
		switch {
		case kind == 3:
			for i := range out {
				out[i] = float32(0 + pcmFloat(src[4*i:]))
			}
		case bits == 8:
			for i := range out {
				out[i] = float32(int(src[i])-128) * (1.0 / 128)
			}
		case bits == 16:
			for i := range out {
				out[i] = float32(int16(little.Uint16(src[2*i:]))) * (1.0 / 32768)
			}
		case bits == 24:
			for i := range out {
				out[i] = float32(pcm24(src[3*i:])) * 0x1p-31
			}
		case bits == 32:
			for i := range out {
				out[i] = float32(int32(little.Uint32(src[4*i:]))) * 0x1p-31
			}
		}
		return
	}
	switch {
	case kind == 3:
		for i := range out {
			out[i] = float32((0 + pcmFloat(src[8*i:]) + pcmFloat(src[8*i+4:])) * .5)
		}
	case bits == 8:
		for i := range out {
			out[i] = float32(int(src[2*i])+int(src[2*i+1])-256) * (1.0 / 256)
		}
	case bits == 16:
		for i := range out {
			a, b := int16(little.Uint16(src[4*i:])), int16(little.Uint16(src[4*i+2:]))
			out[i] = float32(int32(a)+int32(b)) * (1.0 / 65536)
		}
	case bits == 24:
		for i := range out {
			a, b := pcm24(src[6*i:]), pcm24(src[6*i+3:])
			out[i] = float32((a>>1)+(b>>1)) * 0x1p-31
		}
	case bits == 32:
		for i := range out {
			a, b := int32(little.Uint32(src[8*i:])), int32(little.Uint32(src[8*i+4:]))
			out[i] = float32(int64(a)+int64(b)) * 0x1p-32
		}
	}
}

// The largest allowed integer frame fits exactly in 48 signed bits.
// Keep float channels in their original float64 summation order.
func decodeChannels(out []float32, pcm []byte, kind uint16, bits, stride int) {
	// Six-channel 24-bit PCM can accumulate the sign-extended samples
	// in int32 before the original float64 division.
	if bits == 24 && stride == 18 {
		n := pcmSixBlocks(out, pcm)
		out, pcm = out[n:], pcm[n*18:]
		for i := range out {
			p := pcm[:18]
			a := (pcm24(p) >> 8) + (pcm24(p[3:]) >> 8)
			b := (pcm24(p[6:]) >> 8) + (pcm24(p[9:]) >> 8)
			c := (pcm24(p[12:]) >> 8) + (pcm24(p[15:]) >> 8)
			out[i] = float32(float64(a+b+c) / (6 << 23))
			pcm = pcm[18:]
		}
		return
	}
	channels := float64(stride / (bits / 8))
	for i := range out {
		frame := pcm[:stride]
		pcm = pcm[stride:]
		var sum float64
		switch {
		case kind == 3:
			for len(frame) > 0 {
				sum += pcmFloat(frame)
				frame = frame[4:]
			}
		case bits == 8:
			for _, v := range frame {
				sum += float64(int(v) - 128)
			}
			sum *= 0x1p-7
		case bits == 16:
			for len(frame) > 0 {
				sum += float64(int16(little.Uint16(frame)))
				frame = frame[2:]
			}
			sum *= 0x1p-15
		case bits == 24:
			var acc int64
			for len(frame) > 0 {
				acc += int64(pcm24(frame))
				frame = frame[3:]
			}
			sum = float64(acc) * 0x1p-31
		case bits == 32:
			for len(frame) > 0 {
				sum += float64(int32(little.Uint32(frame)))
				frame = frame[4:]
			}
			sum *= 0x1p-31
		}
		out[i] = float32(sum / channels)
	}
}
