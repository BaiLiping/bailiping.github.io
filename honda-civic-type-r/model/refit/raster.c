// Orthogonal edge tests at pixel centers. Points are projected in pixels,
// with reciprocal depth in component 2. Store the closest part at each pixel.
#include <math.h>
#include <stdint.h>

void draw(const double (*p)[3], const int32_t (*tri)[3], int count, int part,
          float *depth, int32_t *id, int width, int height) {
    for (int i = 0; i < count; ++i) {
        const double *a = p[tri[i][0]], *b = p[tri[i][1]], *c = p[tri[i][2]];
        int x0 = (int)ceil(fmin(a[0], fmin(b[0], c[0])) - 0.5);
        int x1 = (int)floor(fmax(a[0], fmax(b[0], c[0])) - 0.5);
        int y0 = (int)ceil(fmin(a[1], fmin(b[1], c[1])) - 0.5);
        int y1 = (int)floor(fmax(a[1], fmax(b[1], c[1])) - 0.5);
        if (x0 < 0) x0 = 0;
        if (x1 >= width) x1 = width - 1;
        if (y0 < 0) y0 = 0;
        if (y1 >= height) y1 = height - 1;
        if (x0 > x1 || y0 > y1) continue;

        double bx = b[0]-a[0], by = b[1]-a[1], cx = c[0]-a[0], cy = c[1]-a[1];
        double area = bx*cy - by*cx;
        if (fabs(area) < 1e-12) continue;
        for (int y = y0; y <= y1; ++y) {
            double dy = y + 0.5 - a[1];
            for (int x = x0; x <= x1; ++x) {
                double dx = x + 0.5 - a[0];
                double u = (dx*cy - dy*cx)/area;
                double v = (dy*bx - dx*by)/area;
                if (u < 0 || v < 0 || u+v > 1) continue;
                float z = a[2] + u*(b[2]-a[2]) + v*(c[2]-a[2]);
                int k = y*width+x;
                if (z > depth[k]) {
                    depth[k] = z;
                    id[k] = part;
                }
            }
        }
    }
}
