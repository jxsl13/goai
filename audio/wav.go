package audio

import (
	"encoding/binary"
	"errors"
	"fmt"
	"math"
)

var little = binary.LittleEndian

// DecodeWAV decodes a RIFF/WAVE recording into mono 16 kHz samples. It
// accepts unsigned 8-bit and signed 16/24/32-bit PCM, and IEEE float32.
// Channels are averaged before resampling.
func DecodeWAV(data []byte) ([]float32, error) {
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
	return decodePCM(pcm, kind, bits, channels, rate, stride)
}

// DecodePCM16 decodes interleaved little-endian signed 16-bit PCM into
// mono 16 kHz samples. The input has no WAV header.
func DecodePCM16(data []byte, rate, channels int) ([]float32, error) {
	if channels < 1 || channels > math.MaxUint16/2 {
		return nil, errors.New("audio: invalid PCM channel count")
	}
	return decodePCM(data, 1, 16, channels, rate, 2*channels)
}

func decodePCM(pcm []byte, kind uint16, bits, channels, rate, stride int) ([]float32, error) {
	width := bits / 8
	if channels < 1 || stride != width*channels || len(pcm)%stride != 0 || !validRate(rate) {
		return nil, errors.New("audio: invalid PCM frame layout or sample rate")
	}
	mono := make([]float32, len(pcm)/stride)
	// PCM16 channels are exact multiples of 2^-15. A mono sample
	// or a pairwise sum fits exactly in float32 and needs no finite scan.
	if kind == 1 && bits == 16 && channels <= 2 {
		n := pcm16Blocks(mono, pcm, channels)
		tail := mono[n:]
		pcm = pcm[n*stride:]
		if channels == 1 {
			for i := range tail {
				tail[i] = float32(int16(little.Uint16(pcm[2*i:]))) * (1.0 / 32768)
			}
		} else {
			for i := range tail {
				a, b := int16(little.Uint16(pcm[4*i:])), int16(little.Uint16(pcm[4*i+2:]))
				tail[i] = float32(int32(a)+int32(b)) * (1.0 / 65536)
			}
		}
		if rate == SampleRate && len(mono) > 0 {
			return mono, nil
		}
		return Resample(mono, rate)
	}
	for i := range mono {
		var sum float64
		for range channels {
			switch {
			case kind == 3:
				sum += float64(math.Float32frombits(little.Uint32(pcm)))
			case bits == 8:
				sum += float64(int(pcm[0])-128) / 128
			case bits == 16:
				sum += float64(int16(little.Uint16(pcm))) / (1 << 15)
			case bits == 24:
				v := int32(pcm[0])<<8 | int32(pcm[1])<<16 | int32(pcm[2])<<24
				sum += float64(v) / (1 << 31)
			case bits == 32:
				sum += float64(int32(little.Uint32(pcm))) / (1 << 31)
			}
			pcm = pcm[width:]
		}
		mono[i] = float32(sum / float64(channels))
	}
	return Resample(mono, rate)
}
