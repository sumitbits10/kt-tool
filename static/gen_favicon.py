"""Generate a simple favicon.ico (16x16 purple square with 'KT' text)."""
import struct
import os

# Create a minimal 16x16 ICO file with a purple/white design
# Using raw BMP data for a simple colored icon

def create_ico():
    width, height = 16, 16
    # Purple color (0xA100FF) in BGRA
    purple = (0xFF, 0x00, 0xA1, 0xFF)  # BGRA
    white = (0xFF, 0xFF, 0xFF, 0xFF)

    # Simple "K" pattern on purple background
    pixels = []
    # K pattern (rough 16x16)
    k_pattern = [
        "PPPPPPPPPPPPPPPP",
        "PPPPPPPPPPPPPPPP",
        "PPWWPPPPPPWWPPPP",
        "PPWWPPPPWWPPPPPP",
        "PPWWPPWWPPPPPPPP",
        "PPWWWWPPPPPPPPPP",
        "PPWWWWPPPPPPPPPP",
        "PPWWPPWWPPPPPPPP",
        "PPWWPPPPWWPPPPPP",
        "PPWWPPPPPPWWPPPP",
        "PPPPPPPPPPPPPPPP",
        "PPPPPPPPPPPPPPPP",
        "PPPPPPPPPPPPPPPP",
        "PPPPPPPPPPPPPPPP",
        "PPPPPPPPPPPPPPPP",
        "PPPPPPPPPPPPPPPP",
    ]

    # BMP rows are bottom-to-top
    for row in reversed(k_pattern):
        for ch in row:
            if ch == 'W':
                pixels.extend(white)
            else:
                pixels.extend(purple)

    pixel_data = bytes(pixels)
    # AND mask (all zeros = fully opaque) - 16 pixels per row, padded to 4 bytes
    and_mask = b'\x00\x00\x00\x00' * height

    # BMP info header (BITMAPINFOHEADER)
    bmp_header = struct.pack('<IiiHHIIiiII',
        40,             # biSize
        width,          # biWidth
        height * 2,     # biHeight (doubled for ICO)
        1,              # biPlanes
        32,             # biBitCount (32-bit BGRA)
        0,              # biCompression
        len(pixel_data) + len(and_mask),  # biSizeImage
        0, 0,           # biXPelsPerMeter, biYPelsPerMeter
        0, 0            # biClrUsed, biClrImportant
    )

    image_data = bmp_header + pixel_data + and_mask

    # ICO header
    ico_header = struct.pack('<HHH', 0, 1, 1)  # reserved, type=ICO, count=1

    # ICO directory entry
    ico_entry = struct.pack('<BBBBHHII',
        width if width < 256 else 0,
        height if height < 256 else 0,
        0,              # color palette
        0,              # reserved
        1,              # color planes
        32,             # bits per pixel
        len(image_data),  # image size
        6 + 16          # offset (header=6 + entry=16)
    )

    return ico_header + ico_entry + image_data


output = os.path.join(os.path.dirname(__file__), 'favicon.ico')
with open(output, 'wb') as f:
    f.write(create_ico())
print(f"Created: {output}")
