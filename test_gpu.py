"""Run with python test_gpu.py on an OpenCL GPU."""
import numpy as np
from main import Ocean


def test_gpu():
    cpu = Ocean(33, "cpu")
    gpu = Ocean(33, "gpu")
    for mode in range(3):
        for o in (cpu, gpu):
            o.reset()
            o.mode = mode
            o.k, o.m, o.soft_scale = 1.7, .8, .6
            o.kick((3, 16, 16), 0, 4)
            o.step(10)
            o.rotor((16, 16, 16), 2)
            o.step(5)
        for attr in ("u", "v", "absorbed", "t"):
            np.testing.assert_allclose(getattr(cpu, attr), getattr(gpu, attr),
                                       rtol=1e-5, atol=2e-6)
        print("Passed mode", mode)


if __name__ == "__main__":
    test_gpu()
