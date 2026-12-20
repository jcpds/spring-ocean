"""OpenCL lattice integration. Each kernel launch is a global synchronization point."""
import numpy as np
import pyopencl as cl

SOURCE = """
float bond(float d, float scale, int mode) {
    if (!mode) return d;
    float r = d / scale;
    float root = sqrt(1.f + r*r);
    return mode == 1 ? d/root : d*root;
}

int interior(int i, int n) {
    int x = i/(n*n)%n, y = i/n%n, z = i%n;
    return x && y && z && x<n-1 && y<n-1 && z<n-1;
}

kernel void kick(global const float *u, global float *v, int n,
                 float coeff, float scale, int mode) {
    int i = get_global_id(0);
    if (!interior(i,n)) return;
    float c = u[i];
    float f = bond(u[i+n*n]-c,scale,mode) + bond(u[i-n*n]-c,scale,mode)
            + bond(u[i+n]-c,scale,mode) + bond(u[i-n]-c,scale,mode)
            + bond(u[i+1]-c,scale,mode) + bond(u[i-1]-c,scale,mode);
    v[i] += coeff*f;
}

kernel void drift(global float *u, global float *v, global const float *decay,
                  global float *loss, int n, float dt) {
    int i = get_global_id(0);
    if (!interior(i,n)) return;
    float sum = 0.f;
    for (int j=i; j<3*n*n*n; j+=n*n*n) {
        float old = v[j], updated = old*decay[i];
        sum += (old-updated)*(old+updated);
        v[j] = updated;
        u[j] += dt*updated;
    }
    loss[i] += sum;
}
"""


class Solver:
    def __init__(self, ocean):
        devices = [d for p in cl.get_platforms()
                   for d in p.get_devices(cl.device_type.GPU)]
        device = max(devices, key=lambda d: ('GTX 1080' in d.name, 'NVIDIA' in d.vendor))
        self.name = device.name.strip()
        ctx = cl.Context([device])
        self.queue = cl.CommandQueue(ctx)
        program = cl.Program(ctx, SOURCE).build()
        self.kick = program.kick
        self.drift = program.drift
        flags = cl.mem_flags
        self.u = cl.Buffer(ctx, flags.READ_WRITE, ocean.u.nbytes)
        self.v = cl.Buffer(ctx, flags.READ_WRITE, ocean.v.nbytes)
        self.decay = cl.Buffer(ctx, flags.READ_ONLY | flags.COPY_HOST_PTR,
                               hostbuf=ocean.damping)
        self.loss = cl.Buffer(ctx, flags.READ_WRITE, ocean.damping.nbytes)
        self.host_loss = np.empty_like(ocean.damping)

    def advance(self, o, dt, count):
        # Host arrays are authoritative between batches for pins and diagnostics.
        q = self.queue
        cl.enqueue_copy(q, self.u, o.u, is_blocking=False)
        cl.enqueue_copy(q, self.v, o.v, is_blocking=False)
        cl.enqueue_fill_buffer(q, self.loss, np.float32(0), 0, self.loss.size)
        args = (q, (o.u.size,), None, self.u, self.v, np.int32(o.n),
                np.float32(.5*dt*o.k/o.m), np.float32(o.soft_scale), np.int32(o.mode))
        for _ in range(count):
            self.kick(*args)
            self.drift(q, (o.n**3,), None, self.u, self.v, self.decay,
                       self.loss, np.int32(o.n), np.float32(dt))
            self.kick(*args)
        cl.enqueue_copy(q, o.u, self.u, is_blocking=False)
        cl.enqueue_copy(q, o.v, self.v, is_blocking=False)
        cl.enqueue_copy(q, self.host_loss, self.loss)
        o.absorbed += .5 * o.m * self.host_loss.sum(dtype=np.float64)
