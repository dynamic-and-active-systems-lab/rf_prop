# Geodesic reference data

`GeodTest-short-every50th.dat` is every 50th line (lines 1, 51, 101, ...) of Karney's
`GeodTest-short.dat`, 200 geodesics on the WGS84 ellipsoid. Taking every 50th line keeps all
nine of the file's categories, which appear in blocks: random, nearly antipodal, short
distances, one end near a pole, ends near opposite poles, nearly meridional, nearly equatorial,
running between vertices, and ending close to vertices.

- **Source:** C. F. F. Karney, "Test set for geodesics" (2010), DOI 10.5281/zenodo.32156.
  Downloaded from https://sourceforge.net/projects/geographiclib/files/testdata/GeodTest-short.dat.gz
  on 2026-12-06. SHA-256 of the downloaded `.gz`:
  `31d376e8158f7af26277d887d7a1e7726e14d172db5a848a1730dd4886ab6121`.
- **Format** (from https://geographiclib.sourceforge.io/C++/doc/geodesic.html, "Test data for
  geodesics"): ten space-separated numbers per line: lat1, lon1 (always 0), azi1, lat2, lon2,
  azi2 (degrees), s12 (meters), a12 (degrees), m12 (meters), S12 (square meters). Point 2 is
  computed from point 1 by the direct problem to about 1e-18 degrees.
- **License:** Creative Commons Zero (public domain dedication), as stated on the Zenodo record.

Regenerate with:

```bash
gunzip -c GeodTest-short.dat.gz | awk 'NR%50==1' > GeodTest-short-every50th.dat
```
