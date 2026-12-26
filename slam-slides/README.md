# SLAM and the autonomy loop

Run `node slam-slides/build.mjs` from the repository root. The generator keeps
the licensed Bento runtime in the existing `index.html`, rebuilds its slide
document, includes the local MathJax bundle and reapplies saved visual edits.

The deck has four pages. The architecture and factor-graph diagrams lead to an
anchored one-dimensional least-squares example, followed by links to the visual
demo and graph notebook. Both original slide IDs remain available.

The example fixes the first pose at zero, with independent equal-variance
increments of +2 m, −1 m and a loop measurement of 0 m. The fitted positions
are 5/3 m and 1/3 m. Each of the three residuals has magnitude 1/3 m.

The visual demo supplies IDs and a known revisit. It fits one camera pose at
frame 19 while keeping previously initialized landmarks fixed. Its separate
planar scan inset uses metric observations. The graph notebook compares
bearing-only bundle adjustment with four and six fixed coordinates on the
same seeded data.
