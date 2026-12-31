from mobile import *
from stretch import warp
from decision import describe, grid, onset


def smoke(directory, bridge):
    rng = np.random.default_rng(4)
    pcm = rng.uniform(-0.1, 0.1, (RATE * 2, 2)).astype("f")
    cut = separate(pcm, bridge, 2)
    assert np.isfinite(cut).all() and abs(cut.std()/pcm.std() - 3) < .01
    shifted = warp(cut, [2*RATE], [2*RATE-2048])
    export(str(Path(directory) / "test.flac"), shifted)
    assert np.isfinite(sf.read(str(Path(directory) / "test.flac"))[0]).all()
    a = np.zeros((RATE * 45, 2), "f")
    for k in range(90):
        a[k*22050:k*22050+256] = pcm[:256]
    assert grid(*onset(a)) is not None
    assert describe(a, a) is not None
    from render import loudness
    assert np.isfinite(loudness(pcm))
    return "passed"
