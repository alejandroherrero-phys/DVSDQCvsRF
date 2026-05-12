import numpy as np

class Hamming74:
    """Vectorized Hamming(7,4) encoder/decoder.
    
    Corrects 1 error per 7-bit block.
    """
    def __init__(self):
        # Parity matrix P and generator matrix G
        # G is systematic: data bits unchanged, parity bits appended
        self.P = np.array([
            [1, 1, 0],
            [1, 0, 1],
            [0, 1, 1],
            [1, 1, 1]
        ], dtype=np.uint8)
        self.G = np.hstack((np.eye(4, dtype=np.uint8), self.P))
        
        # Parity check matrix H for decoding
        self.H = np.hstack((self.P.T, np.eye(3, dtype=np.uint8)))
        
        # Fast syndrome lookup table for error correction
        # Maps syndrome binary value to error bit position
        self.error_map = np.full(8, -1, dtype=int)
        self.error_map[3] = 0  # Syndrome [1,1,0] -> Error in data bit 1
        self.error_map[5] = 1  # Syndrome [1,0,1] -> Error in data bit 2
        self.error_map[6] = 2  # Syndrome [0,1,1] -> Error in data bit 3
        self.error_map[7] = 3  # Syndrome [1,1,1] -> Error in data bit 4
        self.error_map[1] = 4  # Syndrome [1,0,0] -> Error in parity bit 1
        self.error_map[2] = 5  # Syndrome [0,1,0] -> Error in parity bit 2
        self.error_map[4] = 6  # Syndrome [0,0,1] -> Error in parity bit 3

    def encode(self, bitstream):
        """Encode N input bits to N*1.75 logical bits (7/4 code rate)."""
        # Add padding if bitstream length not multiple of 4
        pad_len = (4 - len(bitstream) % 4) % 4
        if pad_len > 0:
            bitstream = np.append(bitstream, np.zeros(pad_len, dtype=np.uint8))
            
        blocks = bitstream.reshape(-1, 4)
        # Encoding: C = D * G (mod 2)
        encoded_blocks = np.dot(blocks, self.G) % 2
        
        return encoded_blocks.flatten(), pad_len

    def decode(self, bitstream, pad_len):
        """Decode and repair errors, extract original video bits."""
        blocks = bitstream.reshape(-1, 7)
        
        # Calculate syndrome: S = R * H.T (mod 2)
        syndromes = np.dot(blocks, self.H.T) % 2
        
        # Convert binary syndromes [s1, s2, s3] to integer (0-7)
        powers = np.array([1, 2, 4], dtype=np.uint8)
        syn_ints = np.dot(syndromes, powers)
        
        # Get error bit positions using fast lookup table
        err_indices = self.error_map[syn_ints]
        
        # Apply correction (bit flip) only on erroneous blocks
        mask = err_indices != -1
        block_indices = np.arange(len(blocks))[mask]
        bit_indices = err_indices[mask]
        blocks[block_indices, bit_indices] ^= 1
        
        # Extract first 4 bits of each block (discard parity)
        decoded_bits = blocks[:, :4].flatten()
        if pad_len > 0:
            decoded_bits = decoded_bits[:-pad_len]
            
        return decoded_bits