"""Join the two upper fender surfaces while preserving the working hood seam."""
import numpy as np
from sides import unit, step
from detail import add_part
from wheels import _strip, _normals


def apply(car):
    parts = {p.name: p for p in car}
    for suffix in ('L', 'R'):
        cowl = parts['Civic_Body_Shell_Cowl_Side_' + suffix]
        fender = parts['Civic_Body_Shell_FrontFender_' + suffix]
        pillar = parts['Civic_Body_Shell_APillar_' + suffix]
        x, y, z = cowl.v.T
        a = abs(z)
        # There is no shut line at the old patch boundary. Seat the leading
        # edge of the cowl on the matching cross-section of the front fender.
        fx, fy, fz = fender.v.T
        sel = (abs(fx - 1102) < 0.08) & (fy > 850) & (fender.n[:, 1] > 0.55)
        i = np.flatnonzero(sel)
        i = i[np.argsort(abs(fz[i]))]
        u = abs(fz[i])
        assert len(i) >= 5 and u[-1] - u[0] > 79
        seam = np.interp(a, [771, 774.2, 790, 854], [1097.5, 1097.5, 1099.57, 1098.0])
        weight = step(x, seam - 14, seam - 0.08) * step(a, 766, 774)
        y += weight * (np.interp(a, u, fy[i]) - y)
        x += weight * (1102.14 - seam)
        guide = np.stack([np.interp(a, u, v[i]) for v in fender.n.T], 1)
        w = step(x, 1057, 1101) * step(cowl.n[:, 1], 0.25, 0.68) * step(a, 770, 774)
        cowl.n = unit(cowl.n + w[:, None] * (guide - cowl.n))

        # Carry the paint up under the A-pillar. Keep the screen molding and
        # the upper hinge swept volume free, including at the hood's open stop.
        px, py, pz = pillar.v.T
        u = [712, 718, 724, 730, 736, 742, 745]
        gap = np.array([9.5, 9.6, 11.0, 13.0, 16.0, 19.0, 20.0])
        w = step(x, 844, 742) * step(a, 763, 743)
        y += w * (np.interp(a, u, gap) - 4) * step(x, 725, 742)
        py -= 1.5 * step(px, 665, 741)
        # Roll the exposed end of the A-pillar down into the cowl, like
        # the narrow joint at the foot of the pillar in the walkaround.
        idx = np.flatnonzero(px > 740)
        edge = pillar.v[idx[np.argsort(abs(pz[idx]))]]
        profile = np.array(
            [[0, 0, 0], [1, -0.45, 0], [1.4, -1.7, 0], [1, -6, 0], [-4, -13, 0], [-14, -19, 0]]
        )
        v, f = _strip(edge[None, :, :] + profile[:, None, :], loop=False)
        if suffix == 'R':
            f = f[:, ::-1]
        add_part(
            car,
            pillar,
            'Civic_Body_Shell_APillar_Seal_' + suffix,
            'Mat_Weatherstrip_Rubber',
            v,
            _normals(v, f),
            f,
        )
