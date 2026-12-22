// Package crc provides the checksums FLAC frames carry: CRC-8 over each frame
// header and CRC-16 over each complete frame. The MD5 of the unencoded audio in
// STREAMINFO is computed with crypto/md5 in package pcm.
package crc
