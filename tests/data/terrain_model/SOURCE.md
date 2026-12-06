# Reference data for the terrain model tests

`itu_p1812_8/` holds the ITU's validation examples for Recommendation ITU-R P.1812-8, used by
`tests/test_terrain_model.py` to check that the wrapper around Py1812 reproduces the ITU's
published basic transmission losses.

## Where it came from

- **Package:** "Validation examples for software implementations of Recommendation ITU-R
  P.1812", the file `P_1812_8.zip` (P.1812 software version 8.0, 15.06.26), linked from the ITU-R
  Study Group 3 software, data and validation page,
  https://www.itu.int/en/ITU-R/study-groups/rsg3/rwp3m/Pages/digprod.aspx
- **Direct link:**
  https://www.itu.int/en/ITU-R/study-groups/rsg3/rwp3m/Software%20Products/P_1812_8.zip
- **Downloaded:** 2026-12-06. SHA-256 of the zip:
  `dfe941f79c07e2fc485c43947fb9ca1a0c0903aa20573480f0268c20c7025a5f`.
- **Copied unchanged from the zip:** `validation_profiles/` (19 terrain profiles with 63
  measurement rows; each row's last column is the expected basic transmission loss in dB) and
  `validation_results/` (the reference code's log for each row, including every intermediate
  loss). The zip's `README.txt` is copied as `ITU_README.txt`. The MATLAB code in the zip was not
  copied.

## License

The zip's `README.txt` (copied here as `ITU_README.txt`) states that the Swiss Federal Office of
Communications (OFCOM) makes the software "available free from copyright restriction", with no
warranty.

**Not included, on purpose:** the ITU's digital maps of refractivity (`DN50.TXT`, `N050.TXT`, in
the Recommendation's own zip). The ITU states they "must not be reproduced or distributed without
explicit written permission from the ITU". The validation profiles carry their own refractivity
values, so the tests do not need the maps.

## Tolerance

The ITU's validation script in the same zip, `validate_p1812.m`, accepts a deviation of 1e-6 dB
(`tol = 1e-6`, applied to field strength, which differs from basic transmission loss by a
constant: P.1812-8 Annex 1 equation (70)). The tests use 1e-6 dB on basic transmission loss.
