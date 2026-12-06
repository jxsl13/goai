package gguf

const nativeBF16DecodeColumns = 4

// directBF16F64Tile1 computes four dot products directly from canonical BF16 weights.
//
//go:noescape
func directBF16F64Tile1(x *float32, weights *byte, dst *float32, k int)

// directBF16F64Tile4x4 shares each weight conversion across four activation rows.
//
//go:noescape
func directBF16F64Tile4x4(x *float32, weights *byte, dst *float32, k, ldc int)
