"""Network-independent tests for the snow API collector."""
from contextlib import redirect_stdout, redirect_stderr
from datetime import date
import importlib.util
from io import BytesIO, StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from urllib.parse import parse_qs, urlparse

from PIL import Image

spec = importlib.util.spec_from_file_location('snow', Path(__file__).resolve().parents[1] / 'scripts/collect-snow.py')
snow = importlib.util.module_from_spec(spec)
spec.loader.exec_module(snow)


def encode(image, fmt, **options):
    blob = BytesIO()
    image.save(blob, format=fmt, **options)
    return blob.getvalue()


def sample(index=0):
    image = Image.new('P', (256, 256), index)
    colors = [(0, 0, 0)] * 256
    colors[0] = (0, 255, 0)
    colors[1] = (240, 240, 128)
    colors[100] = (255, 0, 0)
    colors[103] = (0, 0, 255)
    colors[105] = (0, 191, 255)
    image.putpalette(bytes(v for color in colors for v in color))
    return encode(image, 'PNG', transparency=bytes([0]+[255]*100+[0]*155))


def example(day):
    return day.encode(), b'color', 30


class SnowTests(unittest.TestCase):
    def test_tile_preserves_cloud_bare_ground_and_water(self):
        for index, value in [(0,0), (1,1), (80,80), (100,100), (103,237), (105,250), (109,255)]:
            self.assertEqual(snow.decode_tile(sample(index)).getpixel((0,0)), value)

    def test_blank_or_invalid_images_are_rejected(self):
        for blob in (b'<html/>', encode(Image.new('P',(256,256)), 'PNG'),
                     encode(Image.new('RGB',(256,256)), 'PNG')):
            with self.assertRaises((ValueError, OSError)):
                snow.decode_tile(blob)
        with self.assertRaises(ValueError):
            snow.validate_color(encode(Image.new('RGB',snow.COLOR_SIZE),'JPEG'))

    def test_matching_extent_and_tile_order(self):
        color = Image.new('RGB',snow.COLOR_SIZE)
        color.paste('white', (0,0,500,500))
        jpeg = encode(color, 'JPEG')

        def get(url):
            if 'wms.cgi' in url:
                args = parse_qs(urlparse(url).query)
                self.assertEqual(args['LAYERS'],[snow.COLOR])
                self.assertEqual(args['TIME'],['2026-12-27'])
                self.assertEqual(args['CRS'],['EPSG:3857'])
                west, south, east, north = map(float,args['BBOX'][0].split(','))
                self.assertAlmostEqual((east-west)/(north-south), 1.5)
                return jpeg
            y,x = map(int,url.removesuffix('.png').split('/')[-2:])
            return sample((y-97)*3+(x-41))

        mask, raw, count = snow.observation('2026-12-27',get)
        grid = Image.open(BytesIO(mask))
        self.assertEqual(grid.size,(768,512))
        self.assertEqual(grid.getpixel((0,0)),0)
        self.assertEqual(grid.getpixel((767,511)),5)
        self.assertEqual(raw,jpeg)
        self.assertEqual(count,768*512)

    def test_outage_and_missing_days_preserve_previous_observations(self):
        def offline(_):
            raise OSError('API unavailable')

        with TemporaryDirectory() as tmp, redirect_stdout(StringIO()), redirect_stderr(StringIO()):
            target = Path(tmp)
            first = snow.collect(target,date(2026,12,28),example)
            self.assertEqual(first['latest'],'2026-12-27')
            before = {p.name:p.read_bytes() for p in target.iterdir()}
            with self.assertRaises(RuntimeError):
                snow.collect(target,date(2027,1,4),offline)
            self.assertEqual(before,{p.name:p.read_bytes() for p in target.iterdir()})
            def partial(day):
                return example(day) if day == '2027-01-02' else offline(day)
            second = snow.collect(target,date(2027,1,4),partial)
            self.assertEqual(second['latest'],'2027-01-02')
            self.assertEqual(len(second['days']),8)
            self.assertFalse(snow.verify_live(target,lambda _: b'wrong'))
            self.assertTrue(snow.verify_live(target,lambda url:(target/Path(urlparse(url).path).name).read_bytes()))

    def test_keeps_two_weeks_and_latest_clear_day(self):
        with TemporaryDirectory() as tmp, redirect_stdout(StringIO()):
            target = Path(tmp)
            snow.collect(target,date(2026,12,28),example)
            snow.collect(target,date(2027,1,4),example)
            manifest = snow.collect(target,date(2027,1,11),lambda d:(d.encode(),b'cloud',0))
            self.assertEqual(len(manifest['days']),14)
            self.assertEqual(manifest['latest'],'2027-01-03')
            self.assertEqual(len(list(target.glob('*.png'))),14)


if __name__ == '__main__':
    unittest.main()
