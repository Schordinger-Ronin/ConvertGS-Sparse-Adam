// Full-resolution WSR control ported from ConvertGS sparse42.cu and cks_v7.cu.
// Same per-Gaussian optimizer as the original Wide sweep. Gain tensors are
// identically one in this benchmark. No learned policy is invoked.
#include "../adam/sparse42.cuh"

// One warp reduces a chunk of the unstrided projected footprint. Accumulate
// derivatives with respect to RGB, weight, screen center and 2D shape. Slot 9
// stores the active support used to skip hidden Gaussians and their moments.
__global__ void collect42(Cam c, const Item* items, const int2* jobs, const int* count,
                          const float4* adj, float* grad) {
    if (count[1]) return;
    int idx = idx1(), lane = idx & 31;
    for (int job = idx / 32; job < count[0]; job += gridDim.x * (blockDim.x / 32)) {
        const int2 key = jobs[job];
        const Item e = items[key.x];
        int end = min(e.len, key.y + pixelsPerJob);
        float a[10] = {};
        for (int i = key.y + lane; i < end; i += 32) {
            int row = i / e.width, x = e.left + i - row * e.width, y = e.top + row;
            float dx = x - e.p.x, dy = y - e.p.y, alpha = qpixel(e.p, dx, dy);
            if (alpha < 1.f / 255.f) continue;
            float4 d = adj[x + y * c.w];
            float q = alpha * e.vi;
            float sx = dx * e.p.a + dy * e.p.b, sy = dx * e.p.b + dy * e.p.c;
            float g = q * (d3(un(d), e.col) + d.w);
            a[0] += d.x * q;
            a[1] += d.y * q;
            a[2] += d.z * q;
            a[3] += g;
            a[4] += sx * g;
            a[5] += sy * g;
            a[6] += sx * sx * g;
            a[7] += sx * sy * g;
            a[8] += sy * sy * g;
            a[9] += q;
        }
#pragma unroll
        for (int j = 0; j < 10; j++) {
            float u = sumWarp(a[j]);
            if (!lane) atomicAdd(grad + key.x * 10 + j, u);
        }
    }
}

// gain10 layout per splat: [0] pos, [1] scale, [2] rot, [3] op, [4] dc, [5] sh1, [6] sh2, [7] sh3, [8] w_dc, [9] w_rest
__global__ void spatial_mod75(Cam c, float sigma, Tune t, Buffer42 b, const float* __restrict__ gain10) {
    if (b.count[1]) return;
    for (int k = idx1(); k < b.count[0]; k += gridDim.x * blockDim.x) {
        int2 key = b.jobs[k];
        if (key.y) continue;
        int id = key.x;
        const float* g = b.grad + id * 10;
        if (g[9] <= 0.f) continue;

        Raw42 r = b.raw[id];
        const Item e = b.items[id];
        const Loc p = b.geo[id];
        float iz = 1.f / e.p.z;
        float rx = (e.p.x - .5f * (c.w - 1)) / c.fx, ry = (e.p.y - .5f * (c.h - 1)) / c.fy;
        float limx = .65f * c.w / c.fx, limy = .65f * c.h / c.fy;
        V3 Z = read3(c.R + 8), X = read3(c.R), Y = read3(c.R + 4);
        V3 ex = (X - Z * sat(rx, -limx, limx)) * (c.fx * iz);
        V3 ey = (Y - Z * sat(ry, -limy, limy)) * (c.fy * iz);
        V3 du = e.u * g[6] + e.v * g[7], dv = e.u * g[7] + e.v * g[8];
        V3 gu = unlocal(p, du), gv = unlocal(p, dv);

        float ux = (g[4] - (fabsf(rx) < limx ? d3(gu, Z) * iz : 0.f)) * c.fx * iz;
        float uy = (g[5] - (fabsf(ry) < limy ? d3(gv, Z) * iz : 0.f)) * c.fy * iz;
        float uz = -(d3(du, e.u) + d3(dv, e.v)) * iz - ux * rx - uy * ry - g[3] / (sigma - e.p.z);
        V3 dx = X * ux + Y * uy + Z * uz;
        V3 ds = {du.x * e.u.x + dv.x * e.v.x, du.y * e.u.y + dv.y * e.v.y, du.z * e.u.z + dv.z * e.v.z};
        V3 torque = cross3(gu, ex) + cross3(gv, ey);
        V3 qv = {r.q.y, r.q.z, r.q.w};
        V3 drv = (torque * r.q.x + cross3(torque, qv)) * 2.f;
        float4 dq = {-2.f * d3(torque, qv), drv.x, drv.y, drv.z};
        float doo = g[3] * (1.f - e.p.amp);

        const float* gm = gain10 + 10 * id;
        Moments m = b.state[id];
        float norm = bias42(t, r.step + 1.f);
        float unit = b.units[id].x;

        r.x = r.x - adam42(m.m.x, m.v.x, dx * unit, t, norm) * (t.xy * unit * gm[0]);
        r.s = r.s - adam42(m.m.s, m.v.s, ds, t, norm) * (t.scale * gm[1]);
        r.s = V3{sat(r.s.x, -19.f, 10.f), sat(r.s.y, -19.f, 10.f), sat(r.s.z, -19.f, 10.f)};
        r.logit -= (t.opacity * gm[3]) * scalar42(m.m.logit, m.v.logit, doo, t.b1, t.b2, norm, t.eps);
        float4 q = sum4(r.q, prod4(adam442(m.m.q, m.v.q, dq, t, norm), -(t.rot * gm[2])));
        r.q = prod4(q, rsqrtf(fmaxf(d3(un(q), un(q)) + q.w * q.w, 1.e-18f)));
        r.step += 1.f;
        b.state[id] = m;
        b.raw[id] = r;
        b.geo[id] = loc42(r);
    }
}

__global__ void coeff_mod75(float sigma, Tune t, Buffer42 b, const float* __restrict__ gain10) {
    if (b.count[1]) return;
    for (int k = idx1(); k < b.count[0] * 16; k += gridDim.x * blockDim.x) {
        int2 key = b.jobs[k / 16];
        if (key.y) continue;
        int id = key.x, j = k & 15;
        const float* g = b.grad + id * 10;
        if (g[9] <= 0.f) continue;

        int m = id * 16 + j;
        const Item& e = b.items[id];
        float h[16];
        basis(e.dir, h);
        float4 a = prod4(p4(clipped_col(e, g), g[3] * (1.f - e.p.z / sigma) / e.vi), h[j]);
        float wgain = b.units[id].y;
        a.w *= wgain;

        SHmom u = b.shstate[m];
        float4 da = adam442(u.m, u.v, a, t, bias42(t, b.raw[id].step));
        float4 v = b.sh[m];

        const float* gm = gain10 + 10 * id;
        float cg = (j == 0) ? (t.dc * gm[4])
                 : (j < 4)  ? (t.rest * gm[5])
                 : (j < 9)  ? (t.rest * gm[6])
                            : (t.rest * gm[7]);
        float wg = (j == 0) ? (t.weight * gm[8]) : (t.wrest * gm[9]);

        V3 color = un(v) - un(da) * cg;
        float w = v.w - da.w * wgain * wg;
        b.sh[m] = p4(color, w);
        b.shstate[m] = u;
    }
}

extern "C" int modulated_step75(
    cudaStream_t st, int n, Cam c, Params p, Tune t, Buffer42 b,
    const float4* img, const half* target, float* rgb, float* temp, float* partial,
    float4* adj, const float* gain10
) {
    int pix = c.w * c.h;
    normalize42<<<(pix + 255) / 256, 256, 0, st>>>(img, rgb, pix, p.wb);
    if (t.ssim != 0.f) {
        horizontal42<<<(3 * pix + 255) / 256, 256, 0, st>>>(rgb, target, temp, c.w, c.h);
        vertical42<<<(3 * pix + 255) / 256, 256, 0, st>>>(temp, partial, c.w, c.h, nullptr);
        blurvert42<<<(9 * pix + 255) / 256, 256, 0, st>>>(partial, temp, c.w, c.h);
    }
    end42<<<(pix + 255) / 256, 256, 0, st>>>(t, temp, img, rgb, target, adj, c.w, c.h, p.wb, nullptr);
    cudaMemsetAsync((void*)b.grad, 0, n * 10 * sizeof(float), st);
    collect42<<<12288, 128, 0, st>>>(c, b.items, b.jobs, b.count, adj, (float*)b.grad);
    spatial_mod75<<<2048, 128, 0, st>>>(c, p.sigma, t, b, gain10);
    coeff_mod75<<<4096, 128, 0, st>>>(p.sigma, t, b, gain10);
    return (int)cudaGetLastError();
}
