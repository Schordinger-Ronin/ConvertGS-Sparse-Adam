"""Exercise the released CLI end to end. Only tiny generated data are used."""
import argparse
import json
from pathlib import Path
import tempfile

import numpy as np
from PIL import Image
from plyfile import PlyData, PlyElement
import torch

from main import main
from convertgs.cameras import load_cameras
from convertgs.io import DIRECTION, FIELDS, initialize, load_image, load_wsr_ply, save_wsr_ply
from convertgs.adam import evolve as sampled
from convertgs.full import evolve as full


def fixture(scene):
    """Only seven training images exist. Reading the holdout would fail."""
    meta = scene / 'sparse/0'
    meta.mkdir(parents=True)
    (scene / 'images').mkdir()
    (meta / 'cameras.txt').write_text('1 PINHOLE 81 65 85 85 40.5 32.5\n')
    lines = []
    rng = np.random.default_rng(7)
    for i in range(8):
        lines.append(f'{i+1} 1 0 0 0 {(i-4)*0.06} 0 0 1 {i}.png\n\n')
        if i:
            image = rng.integers(0, 256, (65, 81, 3), dtype=np.uint8)
            Image.fromarray(image).save(scene / 'images' / f'{i}.png')
    (meta / 'images.txt').write_text(''.join(lines))
    torch.manual_seed(5)
    n = 1025
    x = torch.rand(n, 3) - 0.5
    x[:, 2] += 2.
    x[-1, 2] = -2.  # Behind every camera.
    src = dict(means=x, features_dc=torch.randn(n, 1, 3) * 0.2, features_rest=x.new_zeros(n, 15, 3),
               opacities=x.new_zeros(n, 1), scales=x.new_full((n, 3), -3.6), quats=x.new_zeros(n, 4))
    src['quats'][:, 0] = 1.
    save_wsr_ply(scene / 'start.ply', initialize(src, sigma=8.))
    rows = PlyData.read(str(scene / 'start.ply'))['vertex'].data
    fields = [k for k in FIELDS if k not in DIRECTION + ['info']]
    ordered = np.empty(n, dtype=[(k, '<f4') for k in fields])
    for k in fields:
        ordered[k] = rows[k]
    PlyData([PlyElement.describe(ordered, 'vertex')]).write(str(scene / 'ordered.ply'))
    g = load_wsr_ply(scene / 'start.ply', 'cuda')
    cs = load_cameras(scene)
    ims = [load_image(c).half().contiguous().pin_memory() for c in cs]
    return g, cs, ims


def smoke(scene, args):
    g, cs, ims = fixture(scene)
    saved = {k: v.clone() for k, v in g.items()}
    assert len(cs) == 7 and cs[0]['name'] == '1.png'
    a = sampled(g, cs, ims, k=1, stride=1)
    b = full(g, cs, ims, k=1)
    for key in a:
        torch.testing.assert_close(a[key], b[key], rtol=0.001, atol=0.0001)

    def invoke(name, *opts, ordered=False):
        src = 'ordered.ply' if ordered else 'start.ply'
        output = scene / f'{name}.ply'
        r = main(['--input', str(scene / src), '--scene', str(scene), '--output', str(output), *opts])
        assert r == json.loads(output.with_suffix('.timing.json').read_text())
        assert 0 < r['compute_s'] <= r['total_wall_s'] and r['export_s'] > 0
        assert r['feedback_views'] == 7
        y = load_wsr_ply(output, 'cuda')
        assert len(y['means']) == r['output_points']
        if not ordered:
            assert not torch.equal(g['features_dc'], y['features_dc'])
            assert not torch.equal(g['means'], y['means'])
            for k in y:
                assert torch.equal(g[k][-1], y[k][-1]), k
        return r

    assert invoke('sparse', '--steps', '8')['steps'] == 8
    fixed = invoke('full', '--steps', '8', '--method', 'full', '--repeat-three')
    assert fixed['group']['output_index'] == 2 and len(fixed['group']['runs']) == 3
    r = invoke('search', '--seconds', '0.08')
    assert r['matched'] == (abs(r['relative_error']) <= 0.01)
    assert r['search_compute_s'] > r['compute_s']
    if args.j6:
        r = invoke('from_ordered', '--steps', '8', '--budget', '961',
                   '--save-j6', str(scene / 'j6.ply'), ordered=True)
        assert r['output_points'] == 961 and (scene / 'j6.ply').is_file()
    if args.r69:
        r = invoke('live', '--match-r69', args.r69)
        assert r['r69']['seconds'] == r['target_s'] and len(r['r69']['runs']) == 3
    for k in g:
        assert torch.equal(g[k], saved[k]), k
    print('Synthetic GPU checks passed.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--j6', action='store_true')
    parser.add_argument('--r69', help='Trusted checkout of ConvertGS-J6-R69')
    torch.set_num_threads(2)
    with tempfile.TemporaryDirectory() as tmp:
        smoke(Path(tmp), parser.parse_args())
