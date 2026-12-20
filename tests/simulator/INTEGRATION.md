# Camera integration checks after optics unit tests

- Check that equivalent descriptions of the same optical grid give the same sensor image. Verify per-plane photon conservation when binning 50 nm cells onto 115 nm pixels.
- Run complete mirror and stage scans through `capture_scan()`. Check plane order, scan length, 256 × 1900 sensor dimensions and uint16 output.
- Check that repeating an acquisition with the same seed reproduces the frames on each backend and that changing the seed changes the noise.
