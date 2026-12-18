"""
On-disk synthetic detector data: FITS frames plus the detector config that describes them.

This is the file-backed complement to `tests.image_helpers`, which builds DetImage objects
in memory with no IO. Use `image_helpers` when a test only needs an image; use this package
when a test needs the config -> FITS -> DetImage path, or a flow run.
"""
