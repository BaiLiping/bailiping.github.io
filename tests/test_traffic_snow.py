"""Network-independent tests for the snow API collector."""
from contextlib import redirect_stdout, redirect_stderr
from datetime import date
import importlib.util
from io import BytesIO, StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from urllib.parse import urlparse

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
    return day.encode(), 30, [snow.SNOW]


class SnowTests(unittest.TestCase):
    def test_supplemental_satellites_fill_only_missing_land_from_the_same_day(self):
        readings = [[0, 237, 255, 255, 255, 71], [56, 23, 0, 255, 237, 0], [92, 0, 41, 79, 255, 94]]
        def layer_data(day, layer):
            self.assertEqual(day, '2026-12-29')
            row = readings[snow.LAYERS.index(layer)]
            return encode(Image.frombytes('L', (len(row), 1), bytes(row)), 'PNG'), 0
        mask, observed, layers = snow.daily_observation('2026-12-29', layer_data)
        self.assertEqual(list(Image.open(BytesIO(mask)).tobytes()), [0, 237, 0, 79, 255, 71])
        self.assertEqual(observed, 4)
        self.assertEqual(layers, list(snow.LAYERS))

    def test_partial_outage_does_not_replace_a_more_complete_same_day(self):
        def only_last(day, layer):
            if layer != snow.LAYERS[-1]:
                raise OSError('Unavailable')
            return encode(Image.new('L', (2,1), 32), 'PNG'), 2
        with TemporaryDirectory() as tmp, redirect_stdout(StringIO()), redirect_stderr(StringIO()):
            target = Path(tmp)
            today = date(2026,12,30)
            first = snow.collect(target,today,example)
            retry = snow.collect(target,today,lambda d:snow.daily_observation(d,only_last))
            self.assertEqual(first,retry)
            self.assertEqual(snow.daily_observation('2026-12-29',only_last)[1:], (2,[snow.LAYERS[-1]]))

    def test_obscured_pixels_are_missing_but_bare_ground_and_water_are_preserved(self):
        for index, value in [(0,0), (1,1), (80,80), (100,100), (103,237), (105,255), (109,255)]:
            self.assertEqual(snow.decode_tile(sample(index)).getpixel((0,0)), value)

    def test_blank_or_invalid_images_are_rejected(self):
        for blob in (b'<html/>', encode(Image.new('P',(256,256)), 'PNG'),
                     encode(Image.new('RGB',(256,256)), 'PNG')):
            with self.assertRaises((ValueError, OSError)):
                snow.decode_tile(blob)
        with self.assertRaisesRegex(ValueError, 'No coverage'):
            snow.observation('2026-12-27', lambda _: sample(105))

    def test_only_snow_tiles_are_fetched_in_the_correct_order(self):
        def get(url):
            self.assertIn('/VIIRS_NOAA21_NDSI_Snow_Cover/default/2026-12-27/', url)
            y,x = map(int,url.removesuffix('.png').split('/')[-2:])
            return sample((y-96)*4+(x-40))

        mask, count = snow.observation('2026-12-27',get)
        grid = Image.open(BytesIO(mask))
        self.assertEqual(grid.size,(1024,1024))
        for i in range(16):
            self.assertEqual(grid.getpixel((256*(i%4),256*(i//4))),i)
        self.assertEqual(count,1024*1024)

    def test_unpublished_layer_stops_after_one_probe_without_creating_bare_ground(self):
        tile = Image.new('P', (256,256), 0)
        tile.putpalette(bytes(768))
        empty = encode(tile, 'PNG', transparency=0)
        requested = []
        def get(url):
            requested.append(url)
            return empty
        with self.assertRaises(snow.AwaitingData):
            snow.daily_observation('2026-12-30', lambda day, layer:snow.observation(day,get,layer))
        self.assertEqual(requested, [snow.snow_url('2026-12-30',42,97,layer) for layer in snow.LAYERS])

    def test_today_is_published_when_ready_and_a_repeat_has_no_diff(self):
        today = date(2026,12,30)
        def delayed(day):
            if day == today.isoformat():
                raise snow.AwaitingData()
            return example(day)
        with TemporaryDirectory() as tmp, redirect_stdout(StringIO()):
            target = Path(tmp)
            first = snow.collect(target,today,delayed)
            self.assertEqual(first['latest'],'2026-12-29')
            self.assertEqual(len(first['days']),7)
            current = snow.collect(target,today,example)
            self.assertEqual(current['latest'],today.isoformat())
            self.assertEqual(current['latest'],current['checked'])
            before = {p.name:p.read_bytes() for p in target.iterdir()}
            self.assertEqual(snow.collect(target,today,example),current)
            self.assertEqual(snow.collect(target,today,delayed),current)
            self.assertEqual(before,{p.name:p.read_bytes() for p in target.iterdir()})

    def test_hourly_run_rechecks_today_and_yesterday_and_fills_gaps(self):
        requests = []

        def capture(day):
            requests.append(day)
            return example(day)

        with TemporaryDirectory() as tmp, redirect_stdout(StringIO()):
            target = Path(tmp)
            snow.collect(target, date(2026, 12, 28), example)
            daily = snow.collect(target, date(2026, 12, 29), capture)
            self.assertEqual(requests, ['2026-12-29', '2026-12-28'])
            self.assertEqual(daily['checked'], '2026-12-29')
            self.assertEqual(daily['latest'], '2026-12-29')
            self.assertEqual(len(daily['days']), 8)

            requests.clear()
            (target / daily['days'][1]['snow']).unlink()
            resumed = snow.collect(target, date(2026, 12, 31), capture)
            self.assertEqual(requests, ['2026-12-31', '2026-12-30', '2026-12-28'])
            self.assertTrue(all((target / d['snow']).is_file() for d in resumed['days']))
            requests.clear()
            snow.collect(target,date(2026,12,31),capture,refresh_week=True)
            self.assertEqual(requests,[f'2026-12-{day}' for day in range(31,24,-1)])

    def test_outage_and_missing_days_preserve_previous_observations(self):
        def offline(_):
            raise OSError('API unavailable')

        with TemporaryDirectory() as tmp, redirect_stdout(StringIO()), redirect_stderr(StringIO()):
            target = Path(tmp)
            first = snow.collect(target,date(2026,12,28),example)
            self.assertEqual(first['latest'],'2026-12-28')
            self.assertEqual(first['layers'],[snow.SNOW])
            self.assertNotIn('250', first['codes'])
            self.assertEqual(set(first['days'][0]),{'date','observedLandPixels','snow','layers'})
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
            manifest = snow.collect(target,date(2027,1,11),lambda d:(d.encode(),0,[snow.SNOW]))
            self.assertEqual(len(manifest['days']),14)
            self.assertEqual(manifest['latest'],'2027-01-04')
            self.assertEqual(len(list(target.glob('*.png'))),14)


if __name__ == '__main__':
    unittest.main()
