from mesh_tools import *

BASELINES = Path.cwd() / "baselines"


class Editor(GLB):
    def __init__(self, name):
        super().__init__(BASELINES / (name + ".glb"))
        self.by_node = {c: i for i, n in enumerate(self.doc["nodes"]) for c in n.get("children", [])}

    def origin(self, n):
        i = self.lookup[n]
        off = np.zeros(3)
        while i != None:
            ob = self.doc["nodes"][i]
            off += ob.get("translation", 0)
            assert "rotation" not in ob and "scale" not in ob, ob
            i = self.by_node.get(i)
        return off

    def parent(self, n):
        return self.doc["nodes"][self.by_node[self.lookup[n]]]["name"]

    def replace(self, n, attrs, f):
        prims = self.doc["meshes"][self.part(n)["mesh"]]["primitives"]
        prims[0] = self.write_arrays(attrs, f, prims[0]["material"])
        self.decoded[n] = (attrs, f)


class Cast:
    """Ray intersection with a given panel, in assembly coordinates."""

    def __init__(self, g, n, axis=0, s=1):
        self.s = s
        self.order = np.roll(np.arange(3), -axis)
        self.restore = np.argsort(self.order)
        self.tri = np.concatenate(
            [
                ((g.arrays(N)[0]["POSITION"] + g.origin(N))[:, self.order])[g.arrays(N)[1]]
                for N in ([n] if type(n) == str else n)
            ]
        )
        q = self.tri[:, :, 1:]
        self.a = q[:, 0]
        self.e = q[:, 1:] - self.a[:, None, :]
        self.d = np.linalg.det(self.e)
        lo = q.min(1)
        hi = q.max(1)
        self.xy = lo.min(0)
        self.width = np.maximum(hi.max(0) - self.xy, 1e-8) / 55
        self.cells = {}
        for k, (a, b) in enumerate(zip((lo - self.xy) / self.width, (hi - self.xy) / self.width)):
            if abs(self.d[k]) < 1e-11:
                continue
            for i in range(int(a[0]), int(b[0]) + 1):
                for j in range(int(a[1]), int(b[1]) + 1):
                    self.cells.setdefault((i, j), []).append(k)
        self.cells = {k: np.array(v) for k, v in self.cells.items()}

    def __call__(self, u, v):
        pt = np.array([u, v])
        I = self.cells.get(tuple(((pt - self.xy) / self.width).astype(int)))
        if I is None:
            return np.nan
        p = pt - self.a[I]
        a, b = self.e[I, 0], self.e[I, 1]
        d = self.d[I]
        x = (p[:, 0] * b[:, 1] - p[:, 1] * b[:, 0]) / d
        y = (p[:, 1] * a[:, 0] - p[:, 0] * a[:, 1]) / d
        ok = (x >= -1.0e-5) & (y >= -1.0e-5) & (x + y <= 1.00001)
        if not ok.any():
            return np.nan
        h = self.tri[I, :, 0]
        return self.s * np.max(self.s * (h[:, 0] + x * (h[:, 1] - h[:, 0]) + y * (h[:, 2] - h[:, 0]))[ok])

    def p(self, u, v, d=0):
        return np.array([self(u, v) + d * self.s, u, v])[self.restore]

    def samples(self, us, vs, n=4):
        print("  ", np.round(list(vs), 3))
        for u in us:
            print(round(u, 4), np.round([self(u, v) for v in vs], n))
