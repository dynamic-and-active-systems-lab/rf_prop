"""Tests for models/terrain.py: elevation lookup, source priority, GLO-30 tiling, profiles.

The offline tests build small synthetic GeoTIFFs inside the test, so they need no data files.
Tests marked network download real data (GLO-30 tiles, PROJ datum grids).
"""

import math
import time
from pathlib import Path

import numpy as np
import pytest
import rasterio
from pyproj import Transformer
from rasterio.enums import MaskFlags
from rasterio.transform import Affine

from uavrt_sim.models import geometry, scenario, terrain
from uavrt_sim.models.scenario import Bounds, ElevationSource, SiteSpec
from uavrt_sim.models.types import ClutterSpec, GeoPoint

# --- helpers -------------------------------------------------------------------------------------


def write_tif(path, values, x0, y0, dx, dy, crs, nodata=None, dtype="float64"):
    """GeoTIFF whose post (pixel center) [r, c] is at (x0 + c dx, y0 + r dy)."""
    values = np.asarray(values)
    transform = Affine(dx, 0.0, x0 - dx / 2, 0.0, dy, y0 - dy / 2)
    path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(
        path, "w", driver="GTiff", width=values.shape[1], height=values.shape[0], count=1,
        dtype=dtype, crs=crs, transform=transform, nodata=nodata,
    ) as ds:
        ds.write(values.astype(dtype), 1)
    return path


def make_site(folder, sources, bounds, default=None, data_folder=None):
    return SiteSpec(
        name="synthetic",
        folder=Path(folder),
        reference=GeoPoint(0.5 * (bounds.south_deg + bounds.north_deg), 0.5 * (bounds.west_deg + bounds.east_deg)),
        bounds=bounds,
        elevation_sources=tuple(sources),
        default_elevation=tuple(default or [s.name for s in sources]),
        ground_type="wet_ground",
        ground=None,
        clutter=None,
        data_folder=None if data_folder is None else Path(data_folder),
    )


def file_source(name, path, datum="egm2008", surface="bare_earth"):
    return ElevationSource(name, "file", Path(path), datum, surface)


def plane(a, b, c):
    return lambda x, y: a + b * x + c * y


# A tilted plane on a WGS84 latitude-longitude grid around Cumbria.
GEO_PLANE = plane(100.0, 400.0, -250.0)  # meters, with x = lon + 3, y = lat - 54


@pytest.fixture
def geo_plane_site(tmp_path):
    dx = dy = 1.0 / 3600.0
    nx, ny = 400, 300
    x0, y0 = -3.02, 54.47  # west edge, north edge (post centers)
    lon = x0 + dx * np.arange(nx)
    lat = y0 - dy * np.arange(ny)
    lo, la = np.meshgrid(lon, lat)
    z = GEO_PLANE(lo + 3.0, la - 54.0)
    path = write_tif(tmp_path / "dem" / "plane.tif", z, x0, y0, dx, -dy, "EPSG:4326")
    bounds = Bounds(54.40, 54.46, -3.01, -2.92)
    site = make_site(tmp_path, [file_source("plane", path)], bounds)
    return site, (lon.min(), lon.max(), lat.min(), lat.max())


# --- elevation lookup ----------------------------------------------------------------------------


def test_bilinear_is_exact_on_a_tilted_plane(geo_plane_site):
    site, _ = geo_plane_site
    dem = terrain.Dem.from_site(site, ["plane"])
    rng = np.random.default_rng(1)
    lat = rng.uniform(54.40, 54.46, 500)
    lon = rng.uniform(-3.01, -2.92, 500)
    h = dem.elevation_amsl_m(lat, lon)
    np.testing.assert_allclose(h, GEO_PLANE(lon + 3.0, lat - 54.0), rtol=0, atol=1e-8)
    assert h.dtype == np.float64 and h.shape == (500,)
    # Scalar in, 0-d array out.
    h0 = dem.elevation_amsl_m(54.43, -2.96)
    assert h0.shape == ()
    assert float(h0) == pytest.approx(GEO_PLANE(0.04, 0.43), abs=1e-8)
    assert dem.source_name(54.43, -2.96) == ["plane"]


def test_bilinear_reproduces_posts_and_cell_centers(tmp_path):
    """On a non-planar grid, posts are returned exactly and a cell center is the mean of its
    four posts, which is what bilinear interpolation means."""
    z = np.array([[0.0, 10.0, 0.0], [5.0, 100.0, 7.0], [1.0, 2.0, 3.0]])
    d = 0.01
    path = write_tif(tmp_path / "g.tif", z, 10.0, 20.0, d, -d, "EPSG:4326")
    site = make_site(tmp_path, [file_source("g", path)], Bounds(19.985, 19.995, 10.005, 10.015))
    # The 1 km margin would reach past this tiny grid; that is fine, the grid limits coverage.
    dem = terrain.Dem.from_site(site, ["g"])
    assert float(dem.elevation_amsl_m(19.99, 10.01)) == pytest.approx(100.0, abs=1e-9)
    assert float(dem.elevation_amsl_m(19.995, 10.005)) == pytest.approx((0 + 10 + 5 + 100) / 4, abs=1e-9)
    assert float(dem.elevation_amsl_m(19.985, 10.015)) == pytest.approx((100 + 7 + 2 + 3) / 4, abs=1e-9)
    # Corner post of the grid is covered; a hair outside it is not.
    assert float(dem.elevation_amsl_m(19.98, 10.02)) == pytest.approx(3.0, abs=1e-9)
    with pytest.raises(ValueError, match="not covered"):
        dem.elevation_amsl_m(19.98 - 1e-6, 10.02)


def test_outside_coverage_raises(geo_plane_site):
    site, _ = geo_plane_site
    dem = terrain.Dem.from_site(site, ["plane"])
    with pytest.raises(ValueError, match="not covered"):
        dem.elevation_amsl_m([54.43, 55.5], [-2.96, -2.96])
    with pytest.raises(ValueError, match="not covered"):
        dem.source_name(54.43, -4.0)
    with pytest.raises(ValueError, match="lat_deg"):
        dem.elevation_amsl_m(91.0, 0.0)


def test_projected_file_source(tmp_path):
    """A source in a map projection (UTM zone 30N on WGS84, which needs no shift grids):
    heights are a plane in easting and northing, and lookups by latitude and longitude must
    land on it exactly."""
    to_utm = Transformer.from_crs("EPSG:4326", "EPSG:32630", always_xy=True)
    e0, n0 = to_utm.transform(-3.03, 54.475)
    e0, n0 = math.floor(e0), math.ceil(n0)
    d = 5.0
    e = e0 + d * np.arange(1700)
    n = n0 - d * np.arange(1700)
    ee, nn = np.meshgrid(e, n)
    p = plane(50.0, 0.01, -0.02)
    path = write_tif(tmp_path / "utm.tif", p(ee - e0, nn - n0), e0, n0, d, -d, "EPSG:32630")
    site = make_site(tmp_path, [file_source("utm", path)], Bounds(54.40, 54.46, -3.01, -2.92))
    dem = terrain.Dem.from_site(site, ["utm"])
    assert dem.resolution_m == pytest.approx(5.0)
    rng = np.random.default_rng(2)
    lat = rng.uniform(54.40, 54.46, 200)
    lon = rng.uniform(-3.01, -2.92, 200)
    x, y = to_utm.transform(lon, lat)
    np.testing.assert_allclose(dem.elevation_amsl_m(lat, lon), p(np.asarray(x) - e0, np.asarray(y) - n0), atol=1e-7)


# --- priority ------------------------------------------------------------------------------------


@pytest.fixture
def two_sources(tmp_path):
    """'low' (100 m) covers longitudes -3.02 to -2.95; 'high' (200 m) covers -2.97 to -2.90.
    They overlap between -2.97 and -2.95. 'low' has a no-data hole at its center."""
    d = 0.001
    lat_n = 54.47
    nrow = 80
    low = np.full((nrow, 71), 100.0)
    low[38:42, 33:37] = -9999.0
    pl = write_tif(tmp_path / "low.tif", low, -3.02, lat_n, d, -d, "EPSG:4326", nodata=-9999.0)
    ph = write_tif(tmp_path / "high.tif", np.full((nrow, 71), 200.0), -2.97, lat_n, d, -d, "EPSG:4326")
    site = make_site(tmp_path, [file_source("low", pl), file_source("high", ph)], Bounds(54.40, 54.46, -3.01, -2.92))
    return site


def test_priority_order_and_source_name(two_sources):
    lat = np.array([54.43, 54.43, 54.43])
    lon = np.array([-3.00, -2.96, -2.92])  # low only, overlap, high only
    dem = terrain.Dem.from_site(two_sources, ["low", "high"])
    np.testing.assert_allclose(dem.elevation_amsl_m(lat, lon), [100.0, 100.0, 200.0])
    assert dem.source_name(lat, lon) == ["low", "low", "high"]

    dem = terrain.Dem.from_site(two_sources, ["high", "low"])
    np.testing.assert_allclose(dem.elevation_amsl_m(lat, lon), [100.0, 200.0, 200.0])
    assert dem.source_name(lat, lon) == ["low", "high", "high"]


def test_no_data_falls_through_to_next_source(two_sources):
    """'low' has no data around (54.43, -2.985). With 'low' alone that raises; with 'high'
    behind it, it still raises there because 'high' does not reach that far west. A point inside
    'low''s hole but within 'high' does not exist in this layout, so check the hole alone."""
    dem = terrain.Dem.from_site(two_sources, ["low"])
    hole_lat = 54.47 - 0.001 * 39.5
    hole_lon = -3.02 + 0.001 * 34.5
    with pytest.raises(ValueError, match="not covered"):
        dem.elevation_amsl_m(hole_lat, hole_lon)
    # Next to the hole, all four posts have data.
    assert float(dem.elevation_amsl_m(hole_lat, hole_lon - 0.004)) == pytest.approx(100.0)


def test_hole_filled_by_lower_priority_source(tmp_path):
    d = 0.001
    a = np.full((80, 120), 10.0)
    a[30:50, 50:70] = np.nan
    pa = write_tif(tmp_path / "a.tif", a, -3.02, 54.47, d, -d, "EPSG:4326", nodata=np.nan)
    pb = write_tif(tmp_path / "b.tif", np.full((80, 120), 20.0), -3.02, 54.47, d, -d, "EPSG:4326")
    site = make_site(tmp_path, [file_source("a", pa), file_source("b", pb)], Bounds(54.40, 54.46, -3.01, -2.92))
    dem = terrain.Dem.from_site(site, ["a", "b"])
    lat, lon = 54.47 - 0.001 * 40, -3.02 + 0.001 * 60
    assert float(dem.elevation_amsl_m(lat, lon)) == 20.0
    assert dem.source_name(lat, lon) == ["b"]


def test_bad_source_names(geo_plane_site):
    site, _ = geo_plane_site
    with pytest.raises(ValueError, match="no elevation source 'nope'"):
        terrain.Dem.from_site(site, ["nope"])
    with pytest.raises(ValueError, match="twice"):
        terrain.Dem.from_site(site, ["plane", "plane"])
    with pytest.raises(ValueError, match="list of names"):
        terrain.Dem.from_site(site, "plane")


def test_missing_file_says_which_and_where(tmp_path):
    missing = tmp_path / "dem" / "ea_lidar_dtm_1m.tif"
    site = make_site(tmp_path, [file_source("ea", missing, datum="odn")], Bounds(54.40, 54.46, -3.01, -2.92))
    with pytest.raises(FileNotFoundError) as e:
        terrain.ensure_dem(site, ["ea"])
    msg = str(e.value)
    assert str(missing) in msg and "Environment Agency" in msg


def test_file_with_contradicting_vertical_datum_raises(tmp_path):
    path = write_tif(tmp_path / "c.tif", np.zeros((10, 10)), -3.0, 54.5, 0.01, -0.01, "EPSG:4326+5701")
    site = make_site(tmp_path, [file_source("c", path, datum="egm2008")], Bounds(54.42, 54.44, -2.97, -2.95))
    with pytest.raises(terrain.ElevationDataError, match="ODN"):
        terrain.ensure_dem(site, ["c"])


# --- sources made of many tiles (glob patterns) -------------------------------------------------

# A tilted plane in UTM zone 30N (WGS84, so no shift grids are needed) around the Cumbria bounds,
# cut into tiles the way national lidar is: 10 m posts, tiles meeting without shared posts.
UTM = "EPSG:32630"
UTM_PLANE = plane(50.0, 0.01, -0.02)  # meters, of easting and northing from the grid's first post
TILE_BOUNDS = Bounds(54.40, 54.46, -3.01, -2.92)
_TO_UTM = Transformer.from_crs("EPSG:4326", UTM, always_xy=True)


def utm_origin(d=10.0):
    e0, n0 = _TO_UTM.transform(-3.03, 54.475)
    return math.floor(e0 / d) * d, math.ceil(n0 / d) * d


def write_utm_tiles(folder, col_edges, row_edges, d=10.0, skip=(), shift_posts=(0.0, 0.0), prefix="t"):
    """Tiles of UTM_PLANE. Tile (i, j) holds post rows row_edges[i]:row_edges[i + 1] and columns
    col_edges[j]:col_edges[j + 1] of one grid starting at utm_origin(). shift_posts moves every
    post by that many posts in (east, north), off the common grid. Returns the paths written."""
    e0, n0 = utm_origin(d)
    se, sn = shift_posts
    paths = []
    for i in range(len(row_edges) - 1):
        for j in range(len(col_edges) - 1):
            if (i, j) in skip:
                continue
            c = np.arange(col_edges[j], col_edges[j + 1]) + se
            r = np.arange(row_edges[i], row_edges[i + 1]) - sn
            ee, nn = np.meshgrid(e0 + d * c, n0 - d * r)
            path = folder / f"{prefix}_{i}{j}.tif"
            paths.append(write_tif(path, UTM_PLANE(ee - e0, nn - n0), e0 + d * c[0], n0 - d * r[0], d, -d, UTM))
    return paths


def utm_xy(lat, lon):
    x, y = _TO_UTM.transform(lon, lat)
    e0, n0 = utm_origin()
    return np.asarray(x) - e0, np.asarray(y) - n0


COLS = [0, 300, 600, 850]  # 850 posts at 10 m reach past the bounds plus 1 km on every side
ROWS = [0, 400, 850]


def test_glob_of_tiles_is_one_source_exact_across_edges(tmp_path):
    """Six tiles on one grid, read through a glob pattern, behave as one grid: exact on a plane
    everywhere, including between the last post of one tile and the first of the next."""
    write_utm_tiles(tmp_path / "lidar", COLS, ROWS)
    src = file_source("lidar", tmp_path / "lidar" / "*.tif")
    site = make_site(tmp_path, [src], TILE_BOUNDS)
    assert len(terrain.ensure_dem(site, ["lidar"])) == 6
    dem = terrain.Dem.from_site(site, ["lidar"])
    assert len(dem._sources[0].parts) == 1  # mosaicked onto one grid
    assert dem.resolution_m == pytest.approx(10.0)

    rng = np.random.default_rng(3)
    lat = rng.uniform(54.40, 54.46, 400)
    lon = rng.uniform(-3.01, -2.92, 400)
    # Points on every tile edge: halfway between the posts either side of it, along its length.
    e0, n0 = utm_origin()
    from_utm = Transformer.from_crs(UTM, "EPSG:4326", always_xy=True)
    edge_x = [e0 + 10.0 * (c - 0.5) for c in COLS[1:-1]]
    edge_y = [n0 - 10.0 * (r - 0.5) for r in ROWS[1:-1]]
    ys = np.linspace(n0 - 10.0 * 200, n0 - 10.0 * 650, 50)
    xs = np.linspace(e0 + 10.0 * 200, e0 + 10.0 * 650, 50)
    pts = [from_utm.transform(np.full_like(ys, x), ys) for x in edge_x] + [from_utm.transform(xs, np.full_like(xs, y)) for y in edge_y]
    lon = np.concatenate([lon] + [np.asarray(p[0]) for p in pts])
    lat = np.concatenate([lat] + [np.asarray(p[1]) for p in pts])
    np.testing.assert_allclose(dem.elevation_amsl_m(lat, lon), UTM_PLANE(*utm_xy(lat, lon)), rtol=0, atol=1e-7)
    assert set(dem.source_name(lat, lon)) == {"lidar"}


def test_gap_between_tiles_falls_through_to_next_source(tmp_path):
    """With one tile missing, points in the hole (or within one post of it) come from the next
    source; the rest come from the tiles."""
    write_utm_tiles(tmp_path / "lidar", COLS, ROWS, skip={(0, 1)})
    behind = write_tif(tmp_path / "behind.tif", np.full((200, 200), -5.0), -3.05, 54.50, 0.001, -0.001, "EPSG:4326")
    site = make_site(tmp_path, [file_source("lidar", tmp_path / "lidar" / "*.tif"), file_source("behind", behind)], TILE_BOUNDS)
    dem = terrain.Dem.from_site(site, ["lidar", "behind"])
    rng = np.random.default_rng(4)
    lat = rng.uniform(54.40, 54.46, 2000)
    lon = rng.uniform(-3.01, -2.92, 2000)
    x, y = utm_xy(lat, lon)
    fc, fr = x / 10.0, -y / 10.0  # post column and row; rows run south
    in_hole = (fr < ROWS[1]) & (fc > COLS[1] - 1) & (fc < COLS[2])  # one or more posts missing
    assert in_hole.any() and (~in_hole).any()
    h = dem.elevation_amsl_m(lat, lon)
    np.testing.assert_allclose(h[~in_hole], UTM_PLANE(*utm_xy(lat[~in_hole], lon[~in_hole])), rtol=0, atol=1e-7)
    np.testing.assert_allclose(h[in_hole], -5.0, rtol=0, atol=1e-12)
    names = np.array(dem.source_name(lat, lon))
    np.testing.assert_array_equal(names == "behind", in_hole)
    # Without anything behind it, the hole is not covered.
    with pytest.raises(ValueError, match="not covered"):
        terrain.Dem.from_site(site, ["lidar"]).elevation_amsl_m(lat[in_hole][:1], lon[in_hole][:1])


def test_tiles_on_different_grids_are_looked_up_in_turn(tmp_path):
    """Tiles off each other's grid (shifted by half a post, or in another CRS) each form a grid of
    their own. Each is exact inside itself; between two of them, a point needing posts from both
    is not covered."""
    folder = tmp_path / "mixed"
    write_utm_tiles(folder, [0, 300], [0, 850], prefix="a")  # west: on the grid
    write_utm_tiles(folder, [300, 600], [0, 850], shift_posts=(0.5, 0.0), prefix="b")  # middle: half a post east
    # East: a latitude-longitude tile of GEO_PLANE, starting well east of the UTM tiles.
    dx = dy = 1.0 / 3600.0
    lon = -2.94 + dx * np.arange(250)
    lat = 54.47 - dy * np.arange(300)
    lo, la = np.meshgrid(lon, lat)
    write_tif(folder / "c_geo.tif", GEO_PLANE(lo + 3.0, la - 54.0), -2.94, 54.47, dx, -dy, "EPSG:4326")
    site = make_site(tmp_path, [file_source("mixed", folder / "*.tif")], TILE_BOUNDS)
    dem = terrain.Dem.from_site(site, ["mixed"])
    assert len(dem._sources[0].parts) == 3

    from_utm = Transformer.from_crs(UTM, "EPSG:4326", always_xy=True)
    e0, n0 = utm_origin()
    y = n0 - 10.0 * 400.25
    for fc in (100.3, 298.9):  # inside a (columns below about 80 are west of the site plus 1 km)
        lo1, la1 = from_utm.transform(e0 + 10.0 * fc, y)
        assert float(dem.elevation_amsl_m(la1, lo1)) == pytest.approx(float(UTM_PLANE(*utm_xy(la1, lo1))), abs=1e-7)
    for fc in (300.5, 300.9, 450.0, 599.4):  # inside b, whose posts sit at 300.5, 301.5, ...
        lo1, la1 = from_utm.transform(e0 + 10.0 * fc, y)
        assert float(dem.elevation_amsl_m(la1, lo1)) == pytest.approx(float(UTM_PLANE(*utm_xy(la1, lo1))), abs=1e-7)
    lo1, la1 = from_utm.transform(e0 + 10.0 * 300.0, y)  # a's last post is 299, b's first 300.5
    with pytest.raises(ValueError, match="not covered"):
        dem.elevation_amsl_m(la1, lo1)
    la2, lo2 = 54.43, -2.93  # inside c
    assert float(dem.elevation_amsl_m(la2, lo2)) == pytest.approx(GEO_PLANE(lo2 + 3.0, la2 - 54.0), abs=1e-8)
    assert dem.resolution_m == pytest.approx(30.9, abs=0.1)  # the coarsest: c's 1 arc second of latitude


def test_overlapping_tiles_keep_the_first_files_posts(tmp_path):
    """Where tiles on one grid overlap, the first file (by path) wins, except where it has no data."""
    d = 0.001
    first = np.full((80, 80), 1.0)  # columns 0 to 79
    first[30:50, 65:75] = np.nan
    write_tif(tmp_path / "t" / "a.tif", first, -3.02, 54.47, d, -d, "EPSG:4326", nodata=np.nan)
    # Columns 60 to 179 of the same grid; the site plus 1 km reaches column 115.
    write_tif(tmp_path / "t" / "b.tif", np.full((80, 120), 2.0), -3.02 + 60 * d, 54.47, d, -d, "EPSG:4326")
    site = make_site(tmp_path, [file_source("t", tmp_path / "t" / "*.tif")], Bounds(54.40, 54.46, -3.01, -2.92))
    dem = terrain.Dem.from_site(site, ["t"])
    assert len(dem._sources[0].parts) == 1
    lat = 54.47 - d * 40
    assert float(dem.elevation_amsl_m(lat, -3.02 + d * 20)) == 1.0  # a only
    assert float(dem.elevation_amsl_m(lat, -3.02 + d * 61.5)) == 1.0  # both: a wins
    assert float(dem.elevation_amsl_m(lat, -3.02 + d * 70)) == 2.0  # a's hole, filled from b
    assert float(dem.elevation_amsl_m(lat, -3.02 + d * 100)) == 2.0  # b only


def test_no_data_from_nodata_value_and_from_an_internal_mask(tmp_path):
    """Tiles mark missing posts with a nodata value or with an internal mask; both are no data."""
    d = 0.001
    z = np.full((80, 80), 7.0)
    z[30:50, 30:50] = -32768.0
    write_tif(tmp_path / "t" / "a_nodata.tif", z, -3.02, 54.47, d, -d, "EPSG:4326", nodata=-32768.0, dtype="int16")
    path = write_tif(tmp_path / "t" / "b_mask.tif", np.full((80, 80), 9.0), -3.02 + 80 * d, 54.47, d, -d, "EPSG:4326", dtype="float32")
    with rasterio.open(path, "r+") as ds:
        mask = np.full((80, 80), 255, dtype=np.uint8)
        mask[30:50, 30:50] = 0
        ds.write_mask(mask)
    with rasterio.open(path) as ds:  # the two tiles take the two different no-data paths
        assert MaskFlags.per_dataset in ds.mask_flag_enums[0]
    with rasterio.open(tmp_path / "t" / "a_nodata.tif") as ds:
        assert ds.mask_flag_enums[0] == [MaskFlags.nodata]
    site = make_site(tmp_path, [file_source("t", tmp_path / "t" / "*.tif")], Bounds(54.40, 54.46, -3.01, -2.92))
    dem = terrain.Dem.from_site(site, ["t"])
    lat = 54.47 - d * 40
    assert float(dem.elevation_amsl_m(lat, -3.02 + d * 10)) == 7.0
    assert float(dem.elevation_amsl_m(lat, -3.02 + d * 90)) == 9.0
    for col in (40, 120):  # inside each tile's missing block
        with pytest.raises(ValueError, match="not covered"):
            dem.elevation_amsl_m(lat, -3.02 + d * col)


@pytest.mark.parametrize("make_folder", [True, False], ids=["empty-folder", "no-folder"])
def test_pattern_matching_nothing_is_the_missing_file_error(tmp_path, make_folder):
    folder = tmp_path / "data" / "ea_lidar_dtm_1m"
    if make_folder:
        folder.mkdir(parents=True)
        (folder / "NY30sw_DTM_1m.tif.aux.xml").write_text("<not a tile/>")
    site = make_site(tmp_path, [file_source("ea", folder / "*.tif", datum="odn")], TILE_BOUNDS)
    for call in (terrain.ensure_dem, terrain.Dem.from_site):
        with pytest.raises(FileNotFoundError) as e:
            call(site, ["ea"])
        msg = str(e.value)
        assert str(folder) in msg and "'*.tif'" in msg and "Environment Agency" in msg


def test_site_file_glob_is_read_from_the_data_folder(tmp_path, monkeypatch):
    """The Cumbria site file's lidar pattern resolves inside $UAVRT_SIM_DATA, and every tile is found."""
    monkeypatch.setenv(scenario.DATA_DIR_ENV, str(tmp_path))
    site = scenario.load_site(Path(__file__).resolve().parents[1] / "sites" / "cumbria-ambleside" / "site.yaml")
    assert site.data_folder == tmp_path.resolve() / "cumbria-ambleside"
    write_utm_tiles(site.data_folder / "ea_lidar_dtm_1m", COLS, ROWS)
    spec = next(s for s in site.elevation_sources if s.name == "ea_lidar_dtm_1m")
    paths = terrain._file_paths(spec, site)
    assert [p.name for p in paths] == sorted(f"t_{i}{j}.tif" for i in range(2) for j in range(3))
    assert all(p.parent == site.data_folder / "ea_lidar_dtm_1m" for p in paths)


# --- GLO-30 tiles (synthetic, placed in the cache so nothing is downloaded) ----------------------


def write_glo30_tile(folder, lat_floor, lon_floor, dlon_arcsec, fn, nrow=60):
    """A small stand-in for a GLO-30 tile with the bucket's layout: posts from the tile's north
    edge down to one spacing above its south edge, and from its west edge to one spacing short
    of its east edge. Spacing is coarse (1/nrow degree) to keep the file small."""
    dlat = 1.0 / nrow
    dlon = dlon_arcsec / 3600.0 * (3600.0 / nrow)  # scale the real ratio onto the coarse grid
    ncol = round(1.0 / dlon)
    lat = lat_floor + 1 - dlat * np.arange(nrow)
    lon = lon_floor + dlon * np.arange(ncol)
    lo, la = np.meshgrid(lon, lat)
    path = folder / f"{terrain.glo30_tile_id(lat_floor, lon_floor)}.tif"
    return write_tif(path, fn(lo, la), lon_floor, lat_floor + 1, dlon, -dlat, "EPSG:4326", dtype="float64")


def glo30_site(folder, bounds):
    return make_site(folder, [ElevationSource("glo30", "copernicus_glo30", None, "egm2008", "surface")], bounds)


def test_glo30_mosaic_is_seamless_across_tiles(tmp_path):
    """The Cumbria site straddles two tiles (3 degrees west). A plane spread over both tiles
    must come back exact everywhere, including between the last post of one tile and the first
    of the next."""
    fn = plane(300.0, 50.0, 20.0)
    for la, lo in [(54, -4), (54, -3)]:
        write_glo30_tile(tmp_path / "dem", la, lo, 1.5, fn)
    site = glo30_site(tmp_path, Bounds(54.40, 54.46, -3.05, -2.95))
    dem = terrain.Dem.from_site(site, ["glo30"])
    lon = np.linspace(-3.05, -2.95, 1001)
    lat = np.full_like(lon, 54.43)
    np.testing.assert_allclose(dem.elevation_amsl_m(lat, lon), fn(lon, lat), atol=1e-9)
    assert set(dem.source_name(lat, lon)) == {"glo30"}


def test_glo30_latitude_band_seam(tmp_path):
    """At 50 degrees north GLO-30's longitude spacing changes (1 to 1.5 arc seconds). Points
    between the two bands' rows are interpolated along each row, then across: exact for a plane,
    and continuous."""
    fn = plane(10.0, 3.0, 7.0)
    write_glo30_tile(tmp_path / "dem", 49, 5, 1.0, fn)
    write_glo30_tile(tmp_path / "dem", 50, 5, 1.5, fn)
    site = glo30_site(tmp_path, Bounds(49.9, 50.1, 5.3, 5.6))
    dem = terrain.Dem.from_site(site, ["glo30"])
    lat = np.linspace(49.9, 50.1, 2001)
    lon = np.full_like(lat, 5.4321)
    np.testing.assert_allclose(dem.elevation_amsl_m(lat, lon), fn(lon, lat), atol=1e-9)


def test_glo30_cache_goes_to_the_data_folder(tmp_path):
    """With a data folder, GLO-30 tiles are cached in <data folder>/glo30/; without one (a site built
    by hand), in <site folder>/dem/. Tiles placed in the data folder are found and nothing is
    downloaded or written next to the site file."""
    fn = plane(300.0, 50.0, 20.0)
    data = tmp_path / "data" / "synthetic"
    for la, lo in [(54, -4), (54, -3)]:
        write_glo30_tile(data / "glo30", la, lo, 1.5, fn)
    bounds = Bounds(54.40, 54.46, -3.05, -2.95)
    site = make_site(
        tmp_path / "site", [ElevationSource("glo30", "copernicus_glo30", None, "egm2008", "surface")], bounds, data_folder=data
    )
    assert terrain._glo30_folder(site) == data / "glo30"
    paths = terrain.ensure_dem(site, ["glo30"])
    assert sorted(p.name for p in paths) == sorted(f"{terrain.glo30_tile_id(54, lo)}.tif" for lo in (-4, -3))
    assert all(p.parent == data / "glo30" for p in paths)
    dem = terrain.Dem.from_site(site, ["glo30"])
    # The GLO-30 mosaic holds float32, as the real tiles do: about 1e-4 m of rounding at 1,239 m.
    assert float(dem.elevation_amsl_m(54.43, -3.0)) == pytest.approx(fn(-3.0, 54.43), abs=1e-3)
    assert not (tmp_path / "site").exists()
    assert terrain._glo30_folder(glo30_site(tmp_path / "site", bounds)) == tmp_path / "site" / "dem"


def test_glo30_tiles_needed():
    assert terrain._glo30_tiles_needed(54.39, 54.47, -3.03, -2.89) == [(54, -4), (54, -3)]
    assert terrain._glo30_tiles_needed(-36.93, -36.81, 175.12, 175.26) == [(-37, 175)]
    # A point at exactly 55.0 lies on the north row of tile N54; just above, it needs N55 too.
    assert terrain._glo30_tiles_needed(54.9, 55.0, 10.2, 10.3) == [(54, 10), (55, 10)]
    assert terrain.glo30_tile_id(-37, 175) == "Copernicus_DSM_COG_10_S37_00_E175_00_DEM"
    assert terrain.glo30_tile_id(54, -3) == "Copernicus_DSM_COG_10_N54_00_W003_00_DEM"


# --- profiles ------------------------------------------------------------------------------------


def test_profile_ends_spacing_and_order(geo_plane_site):
    site, _ = geo_plane_site
    dem = terrain.Dem.from_site(site, ["plane"])
    tag = (54.41, -3.00)
    drone = (54.455, -2.93)
    p = terrain.terrain_profile(dem, *tag, *drone, spacing_m=25.0)
    length = float(geometry.ground_distance_m(*tag, *drone))
    assert (p.lat_deg[0], p.lon_deg[0]) == tag
    assert (p.lat_deg[-1], p.lon_deg[-1]) == drone
    assert p.distance_m[0] == 0.0
    assert p.distance_m[-1] == pytest.approx(length, abs=1e-9)
    steps = np.diff(p.distance_m)
    assert np.all(steps > 0)
    n = math.ceil(length / 25.0)
    np.testing.assert_allclose(steps, length / n, rtol=1e-12)
    assert steps.max() <= 25.0
    # Each point really is at its stated distance from the tag, along the geodesic.
    np.testing.assert_allclose(geometry.ground_distance_m(tag[0], tag[1], p.lat_deg, p.lon_deg), p.distance_m, atol=1e-6)
    np.testing.assert_allclose(p.ground_amsl_m, GEO_PLANE(p.lon_deg + 3.0, p.lat_deg - 54.0), atol=1e-8)
    assert p.elevation_source == ["plane"] * len(p.distance_m)
    assert p.clutter_class is None and p.clutter_height_m is None


def test_profile_default_spacing_and_clutter(geo_plane_site):
    site, _ = geo_plane_site
    dem = terrain.Dem.from_site(site, ["plane"])
    p = terrain.terrain_profile(dem, 54.41, -3.00, 54.42, -2.99, clutter=ClutterSpec("forest", 15.0))
    assert np.diff(p.distance_m).max() <= dem.resolution_m
    # One arc second of latitude is about 30.9 m at 54 degrees; of longitude, about 18 m.
    assert dem.resolution_m == pytest.approx(30.9, abs=0.1)
    assert p.clutter_class == ["forest"] * len(p.distance_m)
    np.testing.assert_array_equal(p.clutter_height_m, 15.0)


def test_profile_short_path_has_both_ends(geo_plane_site):
    site, _ = geo_plane_site
    dem = terrain.Dem.from_site(site, ["plane"])
    p = terrain.terrain_profile(dem, 54.43, -2.96, 54.43001, -2.96, spacing_m=100.0)
    assert len(p.distance_m) == 2
    with pytest.raises(ValueError, match="coincide"):
        terrain.terrain_profile(dem, 54.43, -2.96, 54.43, -2.96)
    with pytest.raises(ValueError, match="spacing_m"):
        terrain.terrain_profile(dem, 54.43, -2.96, 54.44, -2.96, spacing_m=0.0)


def test_profile_records_each_points_source(two_sources):
    dem = terrain.Dem.from_site(two_sources, ["high", "low"])
    # At 54.42 the path passes south of the no-data hole in 'low'.
    p = terrain.terrain_profile(dem, 54.42, -3.00, 54.42, -2.92, spacing_m=50.0)
    src = np.array(p.elevation_source)
    boundary = -2.97 + 1e-9  # 'high' starts at its first post
    np.testing.assert_array_equal(src == "high", p.lon_deg >= boundary)
    np.testing.assert_allclose(p.ground_amsl_m, np.where(src == "high", 200.0, 100.0))


def test_profile_of_1000_points_is_fast(geo_plane_site):
    site, _ = geo_plane_site
    dem = terrain.Dem.from_site(site, ["plane"])
    length = float(geometry.ground_distance_m(54.401, -3.0, 54.459, -2.93))
    t0 = time.perf_counter()
    for _ in range(10):
        p = terrain.terrain_profile(dem, 54.401, -3.0, 54.459, -2.93, spacing_m=length / 999)
    per_profile_s = (time.perf_counter() - t0) / 10
    assert len(p.distance_m) == 1000
    assert per_profile_s < 0.1


# --- network: real data --------------------------------------------------------------------------

# Two broad, bare plateau summits in the Lake District and North Pennines, both in GLO-30 tile
# N54 W003. Heights are the Ordnance Survey's (meters above Ordnance Datum Newlyn) and positions
# are as given by Wikipedia's articles on each (checked 2026-12-06): Cross Fell, 893 m, grid
# reference NY 687 343; High Street, 828 m, NY 440 110. Those positions are good to about 100 m,
# so the test takes the highest point within 150 m. Steep or rocky summits are a poor check:
# Helvellyn's listed position is on the edge of its east face, where the ground drops 20 m per
# grid post, and peaks narrower than the 30 m post spacing are cut off.
SUMMITS = [("Cross Fell", 54.70277778, -2.48722222, 893.0), ("High Street", 54.492, -2.865, 828.0)]


@pytest.mark.network
def test_glo30_download_and_summit_heights(tmp_path):
    """Downloads one real GLO-30 tile and checks two summits' heights.

    Tolerance 4 m. GLO-30's specified absolute vertical accuracy is 4 m (90% linear error,
    Copernicus DEM product handbook). Two smaller effects push the same way and fit inside it:
    EGM2008 is about 0.6 m below ODN here (this module's datum conversion), and grid posts can
    miss the very top. Measured on 2026-12-06: Cross Fell 1.1 m low, High Street 0.5 m low.
    """
    site = glo30_site(tmp_path, Bounds(54.48, 54.71, -2.88, -2.47))
    paths = terrain.ensure_dem(site, ["glo30"])
    assert [p.name for p in paths] == ["Copernicus_DSM_COG_10_N54_00_W003_00_DEM.tif"]
    mtime = paths[0].stat().st_mtime
    assert terrain.ensure_dem(site, ["glo30"]) == paths and paths[0].stat().st_mtime == mtime  # cached
    dem = terrain.Dem.from_site(site, ["glo30"])
    # Above 50 degrees the longitude spacing is 1.5 arc seconds (27 m here); latitude is 30.9 m.
    assert dem.resolution_m == pytest.approx(30.9, abs=0.2)
    for name, lat, lon, published in SUMMITS:
        de, dn = np.meshgrid(np.arange(-150, 151, 5.0), np.arange(-150, 151, 5.0))
        keep = np.hypot(de, dn) <= 150
        la, lo, _ = geometry.enu_to_geodetic(de[keep], dn[keep], 0.0, GeoPoint(lat, lon, 0.0))
        highest = float(dem.elevation_amsl_m(la, lo).max())
        assert highest == pytest.approx(published, abs=4.0), name


@pytest.mark.network
@pytest.mark.parametrize(
    "datum,crs,lat,lon",
    [("odn", "EPSG:27700", 54.43, -2.96), ("nzvd2016", "EPSG:2193", -36.87, 175.19)],
    ids=["odn-cumbria", "nzvd2016-ponui"],
)
def test_datum_conversion_uses_the_geoid_grids(tmp_path, datum, crs, lat, lon):
    """A flat 100 m surface on a national datum comes back as 100 m plus the datum correction.

    The correction is checked against the two separate grid lookups it should be made of:
    the national geoid's height above the ellipsoid minus EGM2008's. Both use PROJ's grids, so
    this checks the sign and the chaining, not the grids themselves.
    """
    to_xy = Transformer.from_crs("EPSG:4326", crs, always_xy=True)
    x, y = to_xy.transform(lon, lat)
    d = 10.0
    x0, y0 = round(x) - 2000, round(y) + 2000
    path = write_tif(tmp_path / "flat.tif", np.full((400, 400), 100.0), x0, y0, d, -d, crs)
    site = make_site(tmp_path, [file_source("lidar", path, datum=datum)], Bounds(lat - 0.005, lat + 0.005, lon - 0.005, lon + 0.005))
    dem = terrain.Dem.from_site(site, ["lidar"])
    h = float(dem.elevation_amsl_m(lat, lon))

    # National datum heights on the national ellipsoidal frame (ETRS89 for ODN, NZGD2000 for
    # NZVD2016), to ellipsoidal heights on that frame.
    national = {"odn": "EPSG:4258+5701", "nzvd2016": "EPSG:4167+7839"}[datum]
    geoid_national = Transformer.from_crs(national, {"odn": "EPSG:4937", "nzvd2016": "EPSG:4959"}[datum], always_xy=True)
    geoid_egm = Transformer.from_crs("EPSG:9518", "EPSG:4979", always_xy=True)
    n_national = geoid_national.transform(lon, lat, 0.0)[2]  # ellipsoidal height of the datum's zero
    n_egm = geoid_egm.transform(lon, lat, 0.0)[2]
    expected = 100.0 + n_national - n_egm
    assert np.isfinite(n_national) and np.isfinite(n_egm)
    assert abs(n_national) > 10 and abs(n_egm) > 10  # really looked up, not a zero fallback
    assert h == pytest.approx(expected, abs=0.01)
    assert abs(h - 100.0) < 2.0


@pytest.mark.network
@pytest.mark.parametrize(
    "site_name,lidar,n_files",
    [("ponui", "linz_lidar_dem_1m", 4), ("cumbria-ambleside", "ea_lidar_dtm_1m", 6)],
    ids=["ponui", "cumbria"],
)
def test_real_lidar_in_the_data_folder(site_name, lidar, n_files):
    """Each site's lidar, read through its real site file from the shared data folder, opens as
    one mosaicked 1 m grid that covers the reference point. Skipped where the files are not in
    place (they are fetched by hand). Network: it may download GLO-30 and PROJ's datum grids.

    The lidar and GLO-30 must agree at the reference point within 30 m. That is a check for gross
    errors only (a datum applied twice or not at all is about 50 m at both sites, the geoid's
    height above the ellipsoid); the canopy alone puts GLO-30 up to about 19 m above bare earth
    (99th percentile at Ponui, task w1-1).
    """
    site = scenario.load_site(Path(__file__).resolve().parents[1] / "sites" / site_name / "site.yaml")
    spec = next(s for s in site.elevation_sources if s.name == lidar)
    try:
        paths = terrain._file_paths(spec, site)
    except FileNotFoundError:
        pytest.skip(f"{spec.path} is not in place")
    assert len(paths) == n_files
    dem = terrain.Dem.from_site(site, [lidar])
    assert len(dem._sources[0].parts) == 1
    assert dem.resolution_m == pytest.approx(1.0)
    ref = site.reference
    h = float(dem.elevation_amsl_m(ref.lat_deg, ref.lon_deg))
    g = float(terrain.Dem.from_site(site, ["glo30"]).elevation_amsl_m(ref.lat_deg, ref.lon_deg))
    assert abs(g - h) < 30.0
