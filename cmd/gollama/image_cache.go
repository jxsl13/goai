package main

import (
	"container/list"
	"crypto/sha256"
	"encoding/binary"
	"image"

	"github.com/jxsl13/goai/tensor"
	"github.com/jxsl13/goai/vision"
)

// imageCacheBytes holds about 20 images of 448×448 pixels for Qwen3.5-9B,
// or 24 images for Gemma 3 4B.
const imageCacheBytes = 64 << 20

// projectedImage holds the embedding rows of one image. The decoders only
// read the rows, so requests can share them.
type projectedImage struct {
	rows *tensor.Tensor
	grid image.Point // tile grid, zero for a fixed square
}

// imageCache keeps the most recently used projected images of one projector
// within limit bytes. The media slot serializes its use.
type imageCache struct {
	limit, bytes int64
	entries      map[[sha256.Size]byte]*list.Element
	recent       list.List // of cachedImage, latest first
}

type cachedImage struct {
	key   [sha256.Size]byte
	image projectedImage
	bytes int64
}

// project returns the cached rows of an image with the same size and RGB
// pixels, or runs the projector and keeps its result. The projector fixes
// the preprocessing and scales by size, so nothing else affects the rows.
func (c *imageCache) project(img image.Image, run func() (projectedImage, error)) (projectedImage, error) {
	key, err := imageKey(img)
	if err != nil {
		return projectedImage{}, err
	}
	if hit := c.entries[key]; hit != nil {
		c.recent.MoveToFront(hit)
		return hit.Value.(cachedImage).image, nil
	}
	projected, err := run()
	if err != nil {
		return projectedImage{}, err
	}
	projected.rows = projected.rows.Contiguous()
	entry := cachedImage{key, projected, 4 * int64(len(projected.rows.Storage().F32()))}
	if entry.bytes > c.limit {
		return projected, nil
	}
	for c.bytes+entry.bytes > c.limit {
		oldest := c.recent.Remove(c.recent.Back()).(cachedImage)
		delete(c.entries, oldest.key)
		c.bytes -= oldest.bytes
	}
	if c.entries == nil {
		c.entries = make(map[[sha256.Size]byte]*list.Element)
	}
	c.entries[key] = c.recent.PushFront(entry)
	c.bytes += entry.bytes
	return projected, nil
}

// imageKey hashes the size and the RGB bytes that the projectors read.
func imageKey(img image.Image) (key [sha256.Size]byte, err error) {
	size := img.Bounds().Size()
	rgb, err := vision.ResizeRGB(img, size)
	if err != nil {
		return key, err
	}
	h := sha256.New()
	h.Write(binary.LittleEndian.AppendUint64(binary.LittleEndian.AppendUint64(nil, uint64(size.X)), uint64(size.Y)))
	h.Write(rgb)
	h.Sum(key[:0])
	return key, nil
}
